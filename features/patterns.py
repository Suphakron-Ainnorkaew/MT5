"""
Candlestick Pattern Detection — identifies common reversal and
continuation patterns as binary features.
"""

import pandas as pd
from loguru import logger


def add_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect candlestick patterns and add as binary (0/1) columns.

    Works on raw OHLCV data. Patterns detected:
    - Doji
    - Hammer / Inverted Hammer
    - Bullish / Bearish Engulfing
    - Morning Star / Evening Star (simplified)
    - Shooting Star
    """
    out = df.copy()
    o, h, l, c = out["open"], out["high"], out["low"], out["close"]
    body = (c - o).abs()
    full_range = h - l

    # Prevent division by zero
    full_range_safe = full_range.replace(0, 1e-10)
    body_ratio = body / full_range_safe

    upper_shadow = h - pd.concat([o, c], axis=1).max(axis=1)
    lower_shadow = pd.concat([o, c], axis=1).min(axis=1) - l
    is_bullish = c > o
    is_bearish = c < o

    # ── Doji ───────────────────────────────────────────────────────
    # Very small body relative to range
    out["pat_doji"] = (body_ratio < 0.1).astype(float)

    # ── Hammer ─────────────────────────────────────────────────────
    # Small body at top, long lower shadow (≥2× body)
    out["pat_hammer"] = (
        (lower_shadow >= 2 * body) &
        (upper_shadow <= body * 0.5) &
        (body_ratio > 0.05)
    ).astype(float)

    # ── Inverted Hammer ────────────────────────────────────────────
    out["pat_inv_hammer"] = (
        (upper_shadow >= 2 * body) &
        (lower_shadow <= body * 0.5) &
        (body_ratio > 0.05)
    ).astype(float)

    # ── Shooting Star ──────────────────────────────────────────────
    # Like inverted hammer but after uptrend (we just detect the shape)
    out["pat_shooting_star"] = (
        (upper_shadow >= 2 * body) &
        (lower_shadow <= body * 0.3) &
        is_bearish
    ).astype(float)

    # ── Bullish Engulfing ──────────────────────────────────────────
    prev_bearish = is_bearish.shift(1).fillna(False)
    out["pat_bull_engulfing"] = (
        is_bullish &
        prev_bearish &
        (c > o.shift(1)) &
        (o < c.shift(1))
    ).astype(float)

    # ── Bearish Engulfing ──────────────────────────────────────────
    prev_bullish = is_bullish.shift(1).fillna(False)
    out["pat_bear_engulfing"] = (
        is_bearish &
        prev_bullish &
        (o > c.shift(1)) &
        (c < o.shift(1))
    ).astype(float)

    # ── Morning Star (simplified 3-bar) ────────────────────────────
    # Bar1: bearish, Bar2: small body (doji-like), Bar3: bullish closing above Bar1 midpoint
    bar1_bearish = is_bearish.shift(2).fillna(False)
    bar2_small = (body_ratio.shift(1) < 0.2)
    bar3_bullish = is_bullish
    bar1_midpoint = (o.shift(2) + c.shift(2)) / 2
    out["pat_morning_star"] = (
        bar1_bearish & bar2_small & bar3_bullish & (c > bar1_midpoint)
    ).astype(float)

    # ── Evening Star (simplified 3-bar) ────────────────────────────
    bar1_bullish_es = is_bullish.shift(2).fillna(False)
    bar3_bearish = is_bearish
    out["pat_evening_star"] = (
        bar1_bullish_es & bar2_small & bar3_bearish & (c < bar1_midpoint)
    ).astype(float)

    pat_cols = [c for c in out.columns if c.startswith("pat_")]
    total_patterns = out[pat_cols].sum().sum()
    logger.info(f"Detected {int(total_patterns)} pattern occurrences across {len(pat_cols)} types")

    return out
