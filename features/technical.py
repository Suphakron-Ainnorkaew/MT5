"""
Technical Indicators — computes standard trading indicators
using pandas-ta, ready for ML feature input.
"""

import pandas as pd
import pandas_ta as ta
from loguru import logger


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a comprehensive set of technical indicators to OHLCV DataFrame.

    Returns a new DataFrame with indicator columns appended.
    NaN rows at the beginning (warm-up period) are dropped.
    """
    out = df.copy()

    # ── Trend ──────────────────────────────────────────────────────
    out["ema_9"] = ta.ema(out["close"], length=9)
    out["ema_21"] = ta.ema(out["close"], length=21)
    out["ema_50"] = ta.ema(out["close"], length=50)
    out["sma_200"] = ta.sma(out["close"], length=200)

    # EMA crossover features
    out["ema_9_21_diff"] = out["ema_9"] - out["ema_21"]
    out["ema_21_50_diff"] = out["ema_21"] - out["ema_50"]
    out["price_vs_sma200"] = out["close"] - out["sma_200"]

    # MACD
    macd = ta.macd(out["close"], fast=12, slow=26, signal=9)
    if macd is not None:
        out["macd"] = macd.iloc[:, 0]          # MACD line
        out["macd_hist"] = macd.iloc[:, 1]     # Histogram
        out["macd_signal"] = macd.iloc[:, 2]   # Signal line

    # ── Momentum ───────────────────────────────────────────────────
    out["rsi_14"] = ta.rsi(out["close"], length=14)
    out["rsi_7"] = ta.rsi(out["close"], length=7)

    stoch = ta.stoch(out["high"], out["low"], out["close"])
    if stoch is not None:
        out["stoch_k"] = stoch.iloc[:, 0]
        out["stoch_d"] = stoch.iloc[:, 1]

    out["cci_20"] = ta.cci(out["high"], out["low"], out["close"], length=20)
    out["willr_14"] = ta.willr(out["high"], out["low"], out["close"], length=14)
    out["roc_10"] = ta.roc(out["close"], length=10)

    # ── Volatility ─────────────────────────────────────────────────
    out["atr_14"] = ta.atr(out["high"], out["low"], out["close"], length=14)
    out["atr_7"] = ta.atr(out["high"], out["low"], out["close"], length=7)

    bb = ta.bbands(out["close"], length=20, std=2)
    if bb is not None:
        out["bb_upper"] = bb.iloc[:, 0]
        out["bb_mid"] = bb.iloc[:, 1]
        out["bb_lower"] = bb.iloc[:, 2]
        out["bb_width"] = bb.iloc[:, 3] if bb.shape[1] > 3 else out["bb_upper"] - out["bb_lower"]
        out["bb_pct"] = (out["close"] - out["bb_lower"]) / (out["bb_upper"] - out["bb_lower"])

    # ── Volume / Price ─────────────────────────────────────────────
    out["price_change"] = out["close"].pct_change()
    out["price_change_abs"] = out["price_change"].abs()
    out["high_low_range"] = out["high"] - out["low"]
    out["body_size"] = (out["close"] - out["open"]).abs()
    out["upper_shadow"] = out["high"] - out[["open", "close"]].max(axis=1)
    out["lower_shadow"] = out[["open", "close"]].min(axis=1) - out["low"]

    # ── Drop warm-up NaN rows ──────────────────────────────────────
    initial_len = len(out)
    out.dropna(inplace=True)
    dropped = initial_len - len(out)
    logger.info(
        f"Added {len([c for c in out.columns if c not in df.columns])} indicators, "
        f"dropped {dropped} warm-up rows → {len(out)} rows"
    )
    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return list of feature column names (everything except raw OHLCV + target)."""
    exclude = {"open", "high", "low", "close", "volume", "target", "datetime"}
    return [c for c in df.columns if c not in exclude]
