#!/usr/bin/env python3
"""
AI Trading Bot — USD/JPY Signal Alert System
=============================================
Main entry point that orchestrates:
1. Data collection (yfinance)
2. Feature engineering
3. LSTM model prediction
4. Signal generation
5. Telegram alert delivery

Usage:
    python main.py train       # Train/retrain the model
    python main.py run         # Start live signal monitoring
    python main.py backtest    # Run backtest on historical data
    python main.py signal      # Check for signal once (one-shot)
"""

import sys
import time
from pathlib import Path

from loguru import logger

from config.settings import get_settings
from monitoring.logger import setup_logger


def train():
    """Train the LSTM model on historical data."""
    from data.collector import DataCollector
    from data.preprocessor import DataPreprocessor
    from features.technical import add_technical_indicators, get_feature_columns
    from features.patterns import add_candlestick_patterns
    from features.market_structure import add_market_structure
    from models.lstm_model import LSTMModel

    settings = get_settings()
    logger.info("="*60)
    logger.info("  TRAINING MODE")
    logger.info("="*60)

    # 1. Collect data
    collector = DataCollector(settings.trading.symbol)
    df = collector.fetch_historical(
        settings.trading.primary_timeframe,
        days=settings.trading.history_days,
    )
    logger.info(f"Raw data: {len(df)} bars")

    if len(df) < settings.model.min_training_bars:
        logger.error(
            f"Not enough data: {len(df)} bars "
            f"(need {settings.model.min_training_bars})"
        )
        return

    # 2. Add features
    df = add_technical_indicators(df)
    df = add_candlestick_patterns(df)
    df = add_market_structure(df)

    # 3. Create target (price goes up or down)
    preprocessor = DataPreprocessor()
    df = preprocessor.create_target(df, lookahead=1)

    feature_cols = get_feature_columns(df)
    logger.info(f"Features: {len(feature_cols)} columns")

    # 4. Normalize
    df_scaled = preprocessor.fit_transform(df, feature_cols)

    # 5. Create windows
    X, y = preprocessor.create_windows(
        df_scaled, feature_cols,
        window_size=settings.model.lstm_window_size,
    )

    # 6. Split (temporal, NOT random)
    X_train, X_val, y_train, y_val = preprocessor.train_val_split(X, y, val_ratio=0.2)

    # 7. Train
    model = LSTMModel(
        input_size=len(feature_cols),
        hidden_size=settings.model.lstm_hidden_size,
        num_layers=settings.model.lstm_num_layers,
        dropout=settings.model.lstm_dropout,
        learning_rate=settings.model.lstm_learning_rate,
    )

    history = model.train(
        X_train, y_train, X_val, y_val,
        epochs=settings.model.lstm_epochs,
        batch_size=settings.model.lstm_batch_size,
        patience=15,
    )

    # 8. Save
    model_path = str(settings.models_dir / "lstm_usdjpy.pth")
    model.save(model_path)

    # Save preprocessor scaler info
    import pickle
    scaler_path = str(settings.models_dir / "preprocessor.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump({
            "feature_scaler": preprocessor.feature_scaler,
            "price_scaler": preprocessor.price_scaler,
            "feature_cols": feature_cols,
        }, f)
    logger.info(f"Preprocessor saved to {scaler_path}")

    # Final stats
    final_val_acc = history["val_acc"][-1] if history["val_acc"] else 0
    logger.info(f"✅ Training complete! Final Val Accuracy: {final_val_acc:.2%}")


def check_signal():
    """Check for a trading signal based on latest data (one-shot)."""
    import pickle

    from data.collector import DataCollector
    from data.preprocessor import DataPreprocessor
    from features.technical import add_technical_indicators, get_feature_columns
    from features.patterns import add_candlestick_patterns
    from features.market_structure import add_market_structure
    from models.lstm_model import LSTMModel
    from models.signal_generator import SignalGenerator
    from trading.risk_manager import RiskManager
    from alerts.telegram_bot import TelegramAlert
    from data.storage import DataStorage

    settings = get_settings()

    # Load model
    model_path = settings.models_dir / "lstm_usdjpy.pth"
    scaler_path = settings.models_dir / "preprocessor.pkl"

    if not model_path.exists():
        logger.error("Model not found! Run 'python main.py train' first.")
        return

    # Load preprocessor
    with open(scaler_path, "rb") as f:
        scaler_data = pickle.load(f)

    feature_cols = scaler_data["feature_cols"]

    preprocessor = DataPreprocessor()
    preprocessor.feature_scaler = scaler_data["feature_scaler"]
    preprocessor.price_scaler = scaler_data["price_scaler"]
    preprocessor._is_fitted = True

    # Load model
    model = LSTMModel(
        input_size=len(feature_cols),
        hidden_size=settings.model.lstm_hidden_size,
        num_layers=settings.model.lstm_num_layers,
        dropout=settings.model.lstm_dropout,
    )
    model.load(str(model_path))

    # Fetch latest data
    collector = DataCollector(settings.trading.symbol)
    window_size = settings.model.lstm_window_size
    # We need enough bars for features + window
    df = collector.fetch_latest(
        settings.trading.primary_timeframe,
        bars=window_size + 400,  # extra for indicator warm-up (~199 rows dropped)
    )

    if len(df) < window_size + 200:
        logger.error(f"Not enough live data: {len(df)} bars")
        return

    # Add features
    df = add_technical_indicators(df)
    df = add_candlestick_patterns(df)
    df = add_market_structure(df)

    # Scale
    df_scaled = preprocessor.transform(df, feature_cols)

    # Get the last window
    last_window = df_scaled[feature_cols].values[-window_size:]

    # Predict
    prob, pred = model.predict_single(last_window)
    logger.info(f"LSTM prediction: prob_UP={prob:.4f}, direction={'UP' if pred == 1 else 'DOWN'}")

    # Generate signal
    generator = SignalGenerator(
        confidence_threshold=settings.model.confidence_threshold,
        sl_atr_mult=settings.risk.sl_atr_multiplier,
        tp_atr_mult=settings.risk.tp_atr_multiplier,
        min_rr=settings.risk.min_risk_reward_ratio,
    )

    current_bar = df.iloc[-1]
    current_features = df.iloc[-1]

    signal = generator.generate(
        lstm_prob=prob,
        current_bar=current_bar,
        features=current_features,
        timeframe=settings.trading.primary_timeframe.name,
    )

    if signal is None:
        logger.info("No signal generated — conditions not met")
        return

    # Risk calculations
    risk_mgr = RiskManager(
        balance=settings.risk.reference_balance,
        risk_per_trade=settings.risk.risk_per_trade,
        max_daily_signals=settings.risk.max_daily_signals,
    )

    # Check daily limit
    storage = DataStorage()
    today_count = storage.get_today_signal_count()
    if not risk_mgr.can_send_signal(today_count):
        return

    lot_info = risk_mgr.calculate_lot_size(signal.entry_price, signal.sl)

    # Save signal to DB
    signal_id = storage.save_signal(signal.to_dict())

    # Send Telegram alert
    telegram = TelegramAlert(
        bot_token=settings.telegram.bot_token,
        chat_id=settings.telegram.chat_id,
    )
    sent = telegram.send_signal(signal, lot_info)
    if sent:
        storage.mark_signal_sent(signal_id)

    return signal


def _safe_check_signal():
    """
    Wrapper around check_signal that never lets an exception escape.
    A crash inside the scheduled job would otherwise stop the bot silently.
    """
    from datetime import datetime as _dt

    try:
        check_signal()
    except Exception as e:
        logger.exception(f"check_signal failed (recovered, will retry next cycle): {e}")

    # Heartbeat: prove the bot is alive even when no signal fires.
    _maybe_send_heartbeat()


_last_heartbeat_date = None


def _maybe_send_heartbeat():
    """Send a lightweight 'still alive' Telegram message once per day."""
    global _last_heartbeat_date
    from datetime import datetime as _dt
    from alerts.telegram_bot import TelegramAlert

    settings = get_settings()
    if not settings.telegram.is_configured:
        return

    today = _dt.now().date()
    if _last_heartbeat_date == today:
        return
    _last_heartbeat_date = today

    try:
        telegram = TelegramAlert(
            bot_token=settings.telegram.bot_token,
            chat_id=settings.telegram.chat_id,
        )
        telegram.send_text(
            f"✅ Bot ยังทำงานปกติ — {_dt.now():%Y-%m-%d %H:%M} "
            f"({settings.trading.symbol_display} {settings.trading.primary_timeframe.name})"
        )
    except Exception as e:
        logger.warning(f"Heartbeat send failed: {e}")


def run_live():
    """Start the live monitoring loop."""
    from apscheduler.schedulers.blocking import BlockingScheduler

    settings = get_settings()
    interval = settings.trading.live_interval_minutes

    logger.info("="*60)
    logger.info("  LIVE SIGNAL MONITORING")
    logger.info(f"  Checking every {interval} minutes")
    logger.info(f"  Symbol: {settings.trading.symbol_display}")
    logger.info(f"  Timeframe: {settings.trading.primary_timeframe.name}")
    logger.info("="*60)

    # Run once immediately (wrapped — a startup failure must not kill the bot)
    _safe_check_signal()

    # Schedule
    scheduler = BlockingScheduler()
    scheduler.add_job(
        _safe_check_signal,
        "interval",
        minutes=interval,
        id="signal_check",
        max_instances=1,
        misfire_grace_time=300,
        coalesce=True,
    )

    try:
        logger.info(f"Scheduler started — next check in {interval} minutes")
        scheduler.start()
    except KeyboardInterrupt:
        logger.info("Bot stopped by user")
        scheduler.shutdown()


def backtest():
    """Run backtest on historical data."""
    import pickle

    from data.collector import DataCollector
    from data.preprocessor import DataPreprocessor
    from features.technical import add_technical_indicators, get_feature_columns
    from features.patterns import add_candlestick_patterns
    from features.market_structure import add_market_structure
    from models.lstm_model import LSTMModel
    from models.signal_generator import SignalGenerator
    from backtesting.backtest_engine import BacktestEngine

    settings = get_settings()
    logger.info("="*60)
    logger.info("  BACKTEST MODE")
    logger.info("="*60)

    # Load model
    model_path = settings.models_dir / "lstm_usdjpy.pth"
    scaler_path = settings.models_dir / "preprocessor.pkl"

    if not model_path.exists():
        logger.error("Model not found! Run 'python main.py train' first.")
        return

    with open(scaler_path, "rb") as f:
        scaler_data = pickle.load(f)

    feature_cols = scaler_data["feature_cols"]
    preprocessor = DataPreprocessor()
    preprocessor.feature_scaler = scaler_data["feature_scaler"]
    preprocessor.price_scaler = scaler_data["price_scaler"]
    preprocessor._is_fitted = True

    model = LSTMModel(
        input_size=len(feature_cols),
        hidden_size=settings.model.lstm_hidden_size,
        num_layers=settings.model.lstm_num_layers,
        dropout=settings.model.lstm_dropout,
    )
    model.load(str(model_path))

    # Fetch test data (last 90 days, separate from training)
    collector = DataCollector(settings.trading.symbol)
    df = collector.fetch_historical(settings.trading.primary_timeframe, days=90)
    raw_prices = df.copy()

    # Add features
    df = add_technical_indicators(df)
    df = add_candlestick_patterns(df)
    df = add_market_structure(df)

    df_scaled = preprocessor.transform(df, feature_cols)

    # Generate signals for each bar
    generator = SignalGenerator(
        confidence_threshold=settings.model.confidence_threshold,
        sl_atr_mult=settings.risk.sl_atr_multiplier,
        tp_atr_mult=settings.risk.tp_atr_multiplier,
        min_rr=settings.risk.min_risk_reward_ratio,
    )

    window_size = settings.model.lstm_window_size
    signals = []

    logger.info(f"Scanning {len(df) - window_size} bars for signals...")

    for i in range(window_size, len(df)):
        window = df_scaled[feature_cols].values[i - window_size : i]
        prob, pred = model.predict_single(window)

        current_bar = df.iloc[i]
        signal = generator.generate(
            lstm_prob=prob,
            current_bar=current_bar,
            features=current_bar,
            timeframe=settings.trading.primary_timeframe.name,
        )

        if signal:
            # Override datetime to match the bar's actual time
            signal.datetime = str(df.index[i])
            signals.append(signal)

    logger.info(f"Generated {len(signals)} signals")

    if not signals:
        logger.warning("No signals generated — try adjusting confidence threshold")
        return

    # Run backtest
    engine = BacktestEngine(max_bars_to_hold=50)
    result = engine.run(signals, df)

    return result


# ──────────────────────────────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────────────────────────────

def main():
    settings = get_settings()
    setup_logger(settings.log_level, str(settings.logs_dir))

    if len(sys.argv) < 2:
        print(__doc__)
        print("Commands: train | run | backtest | signal")
        sys.exit(1)

    command = sys.argv[1].lower()

    if command == "train":
        train()
    elif command == "run":
        run_live()
    elif command == "backtest":
        backtest()
    elif command == "signal":
        check_signal()
    else:
        print(f"Unknown command: {command}")
        print("Commands: train | run | backtest | signal")
        sys.exit(1)


if __name__ == "__main__":
    main()
