"""
Data Collector — fetches historical and live OHLCV data for USD/JPY
using yfinance (free, no broker account needed).
"""

import time
from datetime import datetime, timedelta
from typing import Optional, Union

import pandas as pd
import yfinance as yf
from loguru import logger

from config.settings import Timeframe

# Network safety: never let a single download hang the whole bot.
_DOWNLOAD_TIMEOUT = 30   # seconds per attempt
_DOWNLOAD_RETRIES = 3    # retry a few times on transient failures
_RETRY_BACKOFF = 5       # seconds between retries


def _to_timeframe(tf: Union[str, Timeframe]) -> Timeframe:
    """Convert a string to Timeframe enum if needed."""
    if isinstance(tf, Timeframe):
        return tf
    # Try matching by value first (e.g. '1h'), then by name (e.g. 'H1')
    for member in Timeframe:
        if tf == member.value or tf.upper() == member.name:
            return member
    raise ValueError(f"Unknown timeframe: {tf}")


# yfinance has limits on how far back intraday data goes:
#   1m  → 7 days
#   5m  → 60 days
#   15m → 60 days
#   30m → 60 days
#   1h  → 730 days
#   1d  → unlimited
_MAX_PERIOD = {
    Timeframe.M1: 7,
    Timeframe.M5: 60,
    Timeframe.M15: 60,
    Timeframe.M30: 60,
    Timeframe.H1: 730,
    Timeframe.D1: 3650,
    Timeframe.W1: 3650,
}


class DataCollector:
    """Fetch OHLCV data from Yahoo Finance."""

    def __init__(self, symbol: str = "USDJPY=X"):
        self.symbol = symbol
        self._ticker = yf.Ticker(symbol)
        logger.info(f"DataCollector initialized for {symbol}")

    # ────────────────────────────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────────────────────────────

    def fetch_historical(
        self,
        timeframe: Union[str, Timeframe] = Timeframe.H1,
        days: Optional[int] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Download historical OHLCV data.

        Parameters
        ----------
        timeframe : Timeframe enum
        days : int, optional — fetch last N days
        start / end : str, optional — date range ("YYYY-MM-DD")

        Returns
        -------
        pd.DataFrame with columns [open, high, low, close, volume]
        """
        timeframe = _to_timeframe(timeframe)
        max_days = _MAX_PERIOD.get(timeframe, 730)

        if days is not None:
            days = min(days, max_days)
            start_dt = datetime.now() - timedelta(days=days)
            start = start_dt.strftime("%Y-%m-%d")
            end = datetime.now().strftime("%Y-%m-%d")
        elif start is None:
            start_dt = datetime.now() - timedelta(days=max_days)
            start = start_dt.strftime("%Y-%m-%d")
            end = datetime.now().strftime("%Y-%m-%d")

        interval = timeframe.value
        # Handle H4 by fetching H1 and resampling
        if timeframe == Timeframe.H4:
            interval = "1h"

        logger.info(
            f"Fetching {self.symbol} | {timeframe.name} | {start} → {end}"
        )

        df = self._download_with_retry(start, end, interval)

        if df is None or df.empty:
            logger.warning("No data returned from yfinance")
            return pd.DataFrame()

        df = self._clean(df)

        # Resample to H4 if needed
        if timeframe == Timeframe.H4:
            df = self._resample_to_4h(df)

        logger.info(f"Fetched {len(df)} bars")
        return df

    def fetch_latest(self, timeframe: Union[str, Timeframe] = Timeframe.H1, bars: int = 100) -> pd.DataFrame:
        """Convenience method: fetch the most recent *bars* of data."""
        timeframe = _to_timeframe(timeframe)
        # Rough estimate of days needed
        # Forex trades ~5 of 7 days, so calendar days must be padded (×7/5)
        # plus a generous buffer to survive holidays/thin yfinance responses.
        if timeframe in (Timeframe.D1, Timeframe.W1):
            days = bars * 2
        elif timeframe == Timeframe.H4:
            days = int((bars * 4) / 24 * 7 / 5) + 10
        elif timeframe == Timeframe.H1:
            days = int(bars / 24 * 7 / 5) + 10
        else:
            minutes_per_bar = int(timeframe.value.replace("m", ""))
            days = int((bars * minutes_per_bar) / (60 * 24) * 7 / 5) + 5

        df = self.fetch_historical(timeframe, days=days)
        return df.tail(bars)

    # ────────────────────────────────────────────────────────────────
    # Internal helpers
    # ────────────────────────────────────────────────────────────────

    def _download_with_retry(self, start: str, end: str, interval: str) -> Optional[pd.DataFrame]:
        """
        Download from yfinance with a hard timeout and retries so a network
        stall can never hang the live scheduler indefinitely.
        """
        last_err: Optional[Exception] = None
        for attempt in range(1, _DOWNLOAD_RETRIES + 1):
            try:
                df = yf.download(
                    self.symbol,
                    start=start,
                    end=end,
                    interval=interval,
                    progress=False,
                    auto_adjust=True,
                    timeout=_DOWNLOAD_TIMEOUT,
                )
                if df is not None and not df.empty:
                    return df
                logger.warning(f"yfinance returned empty (attempt {attempt}/{_DOWNLOAD_RETRIES})")
            except Exception as e:  # network errors, rate limits, etc.
                last_err = e
                logger.warning(
                    f"yfinance download failed (attempt {attempt}/{_DOWNLOAD_RETRIES}): {e}"
                )
            if attempt < _DOWNLOAD_RETRIES:
                time.sleep(_RETRY_BACKOFF)

        if last_err is not None:
            logger.error(f"yfinance download gave up after {_DOWNLOAD_RETRIES} attempts: {last_err}")
        return None

    @staticmethod
    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names and drop NaNs."""
        # Handle MultiIndex columns from yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.columns = [c.lower() for c in df.columns]

        # Ensure expected columns
        expected = ["open", "high", "low", "close", "volume"]
        for col in expected:
            if col not in df.columns:
                if col == "volume":
                    df["volume"] = 0
                else:
                    raise ValueError(f"Missing column: {col}")

        df = df[expected].copy()
        df.dropna(subset=["open", "high", "low", "close"], inplace=True)
        df.index.name = "datetime"
        return df

    @staticmethod
    def _resample_to_4h(df: pd.DataFrame) -> pd.DataFrame:
        """Resample hourly data to 4-hour bars."""
        return df.resample("4h").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }).dropna()
