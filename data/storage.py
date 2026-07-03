"""
Data Storage — SQLite wrapper for persisting OHLCV data,
trade signals, and performance metrics.
"""

import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger


class DataStorage:
    """Lightweight SQLite storage for market data and signals."""

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            db_path = str(Path(__file__).parent / "db" / "trading_bot.db")
        
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._init_tables()
        logger.info(f"DataStorage connected: {db_path}")

    # ────────────────────────────────────────────────────────────────
    # Initialization
    # ────────────────────────────────────────────────────────────────

    def _init_tables(self):
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS ohlcv (
                    datetime TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    volume REAL,
                    PRIMARY KEY (datetime, timeframe)
                );

                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    datetime TEXT NOT NULL,
                    action TEXT NOT NULL,       -- BUY / SELL
                    entry_price REAL,
                    tp REAL,
                    sl REAL,
                    confidence REAL,
                    timeframe TEXT,
                    atr REAL,
                    sent_telegram INTEGER DEFAULT 0,
                    result TEXT,               -- WIN / LOSS / PENDING
                    pnl_pips REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS performance (
                    date TEXT PRIMARY KEY,
                    total_signals INTEGER,
                    wins INTEGER,
                    losses INTEGER,
                    win_rate REAL,
                    total_pips REAL,
                    notes TEXT
                );
            """)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    # ────────────────────────────────────────────────────────────────
    # OHLCV
    # ────────────────────────────────────────────────────────────────

    def save_ohlcv(self, df: pd.DataFrame, timeframe: str):
        """Save OHLCV DataFrame to database (upsert)."""
        records = []
        for dt, row in df.iterrows():
            records.append((
                str(dt), timeframe,
                row["open"], row["high"], row["low"], row["close"],
                row.get("volume", 0),
            ))

        with self._connect() as conn:
            conn.executemany("""
                INSERT OR REPLACE INTO ohlcv
                    (datetime, timeframe, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, records)

        logger.debug(f"Saved {len(records)} OHLCV rows ({timeframe})")

    def load_ohlcv(self, timeframe: str, limit: int = 5000) -> pd.DataFrame:
        """Load OHLCV data from database."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                """SELECT datetime, open, high, low, close, volume
                   FROM ohlcv
                   WHERE timeframe = ?
                   ORDER BY datetime DESC
                   LIMIT ?""",
                conn,
                params=(timeframe, limit),
            )

        if df.empty:
            return df

        df["datetime"] = pd.to_datetime(df["datetime"])
        df.set_index("datetime", inplace=True)
        df.sort_index(inplace=True)
        return df

    # ────────────────────────────────────────────────────────────────
    # Signals
    # ────────────────────────────────────────────────────────────────

    def save_signal(self, signal: dict) -> int:
        """Save a trading signal and return its ID."""
        with self._connect() as conn:
            cursor = conn.execute("""
                INSERT INTO signals
                    (datetime, action, entry_price, tp, sl, confidence, timeframe, atr)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                signal["datetime"],
                signal["action"],
                signal["entry_price"],
                signal["tp"],
                signal["sl"],
                signal["confidence"],
                signal.get("timeframe", ""),
                signal.get("atr", 0),
            ))
            signal_id = cursor.lastrowid

        logger.info(f"Signal #{signal_id} saved: {signal['action']} @ {signal['entry_price']}")
        return signal_id

    def mark_signal_sent(self, signal_id: int):
        """Mark a signal as sent via Telegram."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE signals SET sent_telegram = 1 WHERE id = ?",
                (signal_id,),
            )

    def update_signal_result(self, signal_id: int, result: str, pnl_pips: float):
        """Update signal outcome (WIN/LOSS)."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE signals SET result = ?, pnl_pips = ? WHERE id = ?",
                (result, pnl_pips, signal_id),
            )

    def get_signals(self, limit: int = 50) -> pd.DataFrame:
        """Get recent signals."""
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM signals ORDER BY id DESC LIMIT ?",
                conn,
                params=(limit,),
            )

    def get_today_signal_count(self) -> int:
        """Count signals sent today."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM signals WHERE date(created_at) = date('now')"
            ).fetchone()
            return row[0] if row else 0
