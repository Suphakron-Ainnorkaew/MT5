"""
Signal Generator — combines ML model predictions with technical analysis
to produce actionable Buy/Sell signals with TP and SL.
"""

from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger


@dataclass
class TradeSignal:
    """A structured trading signal."""
    datetime: str
    action: str              # "BUY" or "SELL"
    entry_price: float
    tp: float
    sl: float
    confidence: float        # 0.0 - 1.0
    timeframe: str
    atr: float
    risk_reward: float
    reason: str              # Human-readable explanation

    def to_dict(self) -> dict:
        return asdict(self)


class SignalGenerator:
    """
    Generate trading signals by combining:
    1. LSTM probability (direction prediction)
    2. Technical indicator confirmation
    3. Risk/reward calculation using ATR
    """

    def __init__(
        self,
        confidence_threshold: float = 0.65,
        sl_atr_mult: float = 1.5,
        tp_atr_mult: float = 2.5,
        min_rr: float = 1.5,
    ):
        self.confidence_threshold = confidence_threshold
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.min_rr = min_rr
        logger.info(
            f"SignalGenerator: threshold={confidence_threshold}, "
            f"SL={sl_atr_mult}×ATR, TP={tp_atr_mult}×ATR, min_RR={min_rr}"
        )

    def generate(
        self,
        lstm_prob: float,
        current_bar: pd.Series,
        features: pd.Series,
        timeframe: str = "H1",
    ) -> Optional[TradeSignal]:
        """
        Evaluate whether to generate a signal.

        Parameters
        ----------
        lstm_prob : float — model's probability of UP move (0..1)
        current_bar : pd.Series — latest OHLCV bar
        features : pd.Series — latest computed features
        timeframe : str

        Returns
        -------
        TradeSignal or None
        """
        atr = features.get("atr_14", 0)
        if atr <= 0:
            logger.debug("ATR is zero, skipping signal")
            return None

        close = current_bar["close"]
        rsi = features.get("rsi_14", 50)
        macd_hist = features.get("macd_hist", 0)
        trend_20 = features.get("trend_20", 0)
        ema_9_21 = features.get("ema_9_21_diff", 0)

        # ── Determine direction ────────────────────────────────────
        is_buy = lstm_prob >= 0.5
        confidence = lstm_prob if is_buy else (1 - lstm_prob)

        # ── Confidence must meet threshold ─────────────────────────
        if confidence < self.confidence_threshold:
            logger.debug(
                f"Confidence {confidence:.2%} below threshold {self.confidence_threshold:.2%}"
            )
            return None

        # ── Technical confirmation (boost/reduce confidence) ───────
        confirmations = 0
        reasons = []

        if is_buy:
            if rsi < 70:
                confirmations += 1
            if rsi < 30:
                confirmations += 1
                reasons.append("RSI oversold")
            if macd_hist > 0:
                confirmations += 1
                reasons.append("MACD bullish")
            if trend_20 > 0:
                confirmations += 1
                reasons.append("Trend UP")
            if ema_9_21 > 0:
                confirmations += 1
                reasons.append("EMA9 > EMA21")
        else:
            if rsi > 30:
                confirmations += 1
            if rsi > 70:
                confirmations += 1
                reasons.append("RSI overbought")
            if macd_hist < 0:
                confirmations += 1
                reasons.append("MACD bearish")
            if trend_20 < 0:
                confirmations += 1
                reasons.append("Trend DOWN")
            if ema_9_21 < 0:
                confirmations += 1
                reasons.append("EMA9 < EMA21")

        # Need at least 2 technical confirmations
        if confirmations < 2:
            logger.debug(f"Only {confirmations} confirmations, need ≥2")
            return None

        # ── Calculate TP / SL ──────────────────────────────────────
        if is_buy:
            sl = close - (atr * self.sl_atr_mult)
            tp = close + (atr * self.tp_atr_mult)
            action = "BUY"
        else:
            sl = close + (atr * self.sl_atr_mult)
            tp = close - (atr * self.tp_atr_mult)
            action = "SELL"

        # Risk:Reward check
        risk = abs(close - sl)
        reward = abs(tp - close)
        rr = reward / risk if risk > 0 else 0

        if rr < self.min_rr:
            logger.debug(f"R:R {rr:.2f} below minimum {self.min_rr}")
            return None

        # ── Build signal ───────────────────────────────────────────
        # Round to 3 decimal places (JPY pairs)
        signal = TradeSignal(
            datetime=datetime.now().strftime("%Y-%m-%d %H:%M"),
            action=action,
            entry_price=round(close, 3),
            tp=round(tp, 3),
            sl=round(sl, 3),
            confidence=round(confidence, 4),
            timeframe=timeframe,
            atr=round(atr, 5),
            risk_reward=round(rr, 2),
            reason=f"LSTM {confidence:.0%} + " + ", ".join(reasons) if reasons else f"LSTM {confidence:.0%}",
        )

        logger.info(
            f"🔔 Signal: {action} @ {close:.3f} | "
            f"TP={tp:.3f} SL={sl:.3f} | "
            f"R:R={rr:.2f} | Conf={confidence:.2%}"
        )
        return signal
