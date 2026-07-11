"""
Configuration settings for the AI Trading Bot.
Uses Pydantic for validation and .env for secrets.
"""

from pathlib import Path
from enum import Enum
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.parent

# Absolute path so .env is found no matter what the working directory is
# (e.g. when launched by Windows Task Scheduler as SYSTEM).
ENV_FILE = str(PROJECT_ROOT / "config" / ".env")


class Environment(str, Enum):
    DEMO = "demo"
    LIVE = "live"


class Timeframe(str, Enum):
    """Timeframes mapped to yfinance interval strings."""
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"    # Note: yfinance doesn't support 4h natively, we resample
    D1 = "1d"
    W1 = "1wk"


# ──────────────────────────────────────────────────────────────────────
# Settings Classes
# ──────────────────────────────────────────────────────────────────────

class TelegramSettings(BaseSettings):
    """Telegram bot configuration."""
    bot_token: str = Field("", alias="TELEGRAM_BOT_TOKEN")
    chat_id: str = Field("", alias="TELEGRAM_CHAT_ID")

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    model_config = {"env_file": ENV_FILE, "env_file_encoding": "utf-8", "extra": "ignore"}


class TradingSettings(BaseSettings):
    """Trading parameters."""
    symbol: str = Field("USDJPY=X", alias="SYMBOL", description="Yahoo Finance symbol for USD/JPY")
    symbol_display: str = "USD/JPY"

    # Timeframes for analysis
    timeframes: list[Timeframe] = [Timeframe.M15, Timeframe.H1, Timeframe.D1]
    primary_timeframe: Timeframe = Timeframe.H1

    # Data
    history_days: int = 720  # ~2 years (yfinance H1 limit is 730 days)
    live_interval_minutes: int = 60  # Check for signals every N minutes

    model_config = {"env_file": ENV_FILE, "env_file_encoding": "utf-8", "extra": "ignore"}


class RiskSettings(BaseSettings):
    """Risk management parameters."""
    risk_per_trade: float = Field(
        0.01, alias="RISK_PER_TRADE",
        description="Fraction of balance to risk per trade (0.01 = 1%)"
    )
    max_daily_signals: int = Field(
        10, alias="MAX_DAILY_SIGNALS",
        description="Maximum signals to send per day"
    )

    # TP/SL parameters (ATR-based)
    sl_atr_multiplier: float = 1.5
    tp_atr_multiplier: float = 2.5
    min_risk_reward_ratio: float = 1.5

    # Reference balance for lot size suggestions
    reference_balance: float = 10000.0

    @field_validator("risk_per_trade")
    @classmethod
    def validate_risk(cls, v: float) -> float:
        if not 0.001 <= v <= 0.1:
            raise ValueError("risk_per_trade must be between 0.1% and 10%")
        return v

    model_config = {"env_file": ENV_FILE, "env_file_encoding": "utf-8", "extra": "ignore"}


class ModelSettings(BaseSettings):
    """ML model parameters."""
    # LSTM
    lstm_window_size: int = 60
    lstm_hidden_size: int = 128
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.2
    lstm_learning_rate: float = 0.001
    lstm_epochs: int = 100
    lstm_batch_size: int = 32

    # Signal
    confidence_threshold: float = Field(
        0.60, alias="CONFIDENCE_THRESHOLD",
        description="Min model confidence to emit a signal (0.5-1.0)"
    )

    # Retraining
    retrain_interval_days: int = 7
    min_training_bars: int = 5000

    model_config = {"env_file": ENV_FILE, "env_file_encoding": "utf-8", "extra": "ignore"}


class AppSettings(BaseSettings):
    """Top-level application settings that wires everything together."""
    environment: Environment = Field(Environment.DEMO, alias="ENVIRONMENT")
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    # Sub-settings (initialized eagerly so .env is read once)
    telegram: TelegramSettings = Field(default_factory=TelegramSettings)
    trading: TradingSettings = Field(default_factory=TradingSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)

    # Paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data" / "db")
    models_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "models" / "trained")
    logs_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "logs")

    def model_post_init(self, __context) -> None:
        # Create directories
        for d in [self.data_dir, self.models_dir, self.logs_dir]:
            d.mkdir(parents=True, exist_ok=True)

    model_config = {"env_file": ENV_FILE, "env_file_encoding": "utf-8", "extra": "ignore"}


# ──────────────────────────────────────────────────────────────────────
# Singleton accessor
# ──────────────────────────────────────────────────────────────────────

_settings: Optional[AppSettings] = None


def get_settings() -> AppSettings:
    """Return the global settings singleton."""
    global _settings
    if _settings is None:
        _settings = AppSettings()
    return _settings
