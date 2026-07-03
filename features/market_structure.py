"""
Market Structure Analysis — detects support/resistance levels
and trend direction.
"""

import numpy as np
import pandas as pd
from loguru import logger


def add_market_structure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add market structure features:
    - Trend direction (based on higher highs / lower lows)
    - Distance to recent support / resistance
    - Swing high / swing low detection
    """
    out = df.copy()

    # ── Swing Highs & Lows (using local extrema, window=5) ─────
    window = 5
    out["swing_high"] = _detect_swing_highs(out["high"], window)
    out["swing_low"] = _detect_swing_lows(out["low"], window)

    # ── Nearest Support & Resistance ───────────────────────────────
    out["nearest_resistance"] = _rolling_nearest_level(out, "swing_high", "high", lookback=50)
    out["nearest_support"] = _rolling_nearest_level(out, "swing_low", "low", lookback=50)

    # Distance from current price to S/R (in price units)
    out["dist_to_resistance"] = out["nearest_resistance"] - out["close"]
    out["dist_to_support"] = out["close"] - out["nearest_support"]

    # ── Trend Direction ────────────────────────────────────────────
    out["trend_20"] = _trend_direction(out["close"], period=20)
    out["trend_50"] = _trend_direction(out["close"], period=50)

    # ── Higher Highs / Lower Lows counter ──────────────────────────
    out["hh_count"] = _count_higher_highs(out["high"], window=10)
    out["ll_count"] = _count_lower_lows(out["low"], window=10)

    # Fill NaNs introduced by rolling calculations
    out.ffill(inplace=True)
    out.fillna(0, inplace=True)

    logger.info("Added market structure features (S/R, trend, swing H/L)")
    return out


# ──────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────

def _detect_swing_highs(highs: pd.Series, window: int = 5) -> pd.Series:
    """Mark bars that are local maxima within the window."""
    result = pd.Series(0.0, index=highs.index)
    for i in range(window, len(highs) - window):
        if highs.iloc[i] == highs.iloc[i - window : i + window + 1].max():
            result.iloc[i] = 1.0
    return result


def _detect_swing_lows(lows: pd.Series, window: int = 5) -> pd.Series:
    """Mark bars that are local minima within the window."""
    result = pd.Series(0.0, index=lows.index)
    for i in range(window, len(lows) - window):
        if lows.iloc[i] == lows.iloc[i - window : i + window + 1].min():
            result.iloc[i] = 1.0
    return result


def _rolling_nearest_level(
    df: pd.DataFrame, swing_col: str, price_col: str, lookback: int
) -> pd.Series:
    """
    For each bar, find the most recent swing high/low price
    within the lookback window.
    """
    result = pd.Series(np.nan, index=df.index)
    prices = df[price_col].values
    swings = df[swing_col].values

    last_level = np.nan
    for i in range(len(df)):
        if swings[i] == 1.0:
            last_level = prices[i]
        result.iloc[i] = last_level

    return result


def _trend_direction(close: pd.Series, period: int) -> pd.Series:
    """
    Simple trend direction:
     +1 = uptrend (price > SMA)
     -1 = downtrend (price < SMA)
      0 = sideways
    """
    sma = close.rolling(period).mean()
    diff = close - sma
    std = close.rolling(period).std()

    trend = pd.Series(0.0, index=close.index)
    trend[diff > 0.5 * std] = 1.0
    trend[diff < -0.5 * std] = -1.0
    return trend


def _count_higher_highs(highs: pd.Series, window: int = 10) -> pd.Series:
    """Count consecutive higher highs in the recent window."""
    result = pd.Series(0.0, index=highs.index)
    for i in range(window, len(highs)):
        segment = highs.iloc[i - window : i]
        count = 0
        for j in range(1, len(segment)):
            if segment.iloc[j] > segment.iloc[j - 1]:
                count += 1
        result.iloc[i] = count
    return result


def _count_lower_lows(lows: pd.Series, window: int = 10) -> pd.Series:
    """Count consecutive lower lows in the recent window."""
    result = pd.Series(0.0, index=lows.index)
    for i in range(window, len(lows)):
        segment = lows.iloc[i - window : i]
        count = 0
        for j in range(1, len(segment)):
            if segment.iloc[j] < segment.iloc[j - 1]:
                count += 1
        result.iloc[i] = count
    return result
