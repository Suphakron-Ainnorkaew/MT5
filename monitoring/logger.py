"""
Logger — centralized logging setup using loguru.
"""

import sys
from pathlib import Path
from loguru import logger


def setup_logger(log_level: str = "INFO", log_dir: str = "logs"):
    """
    Configure loguru for the trading bot.
    - Console output with color
    - Daily rotating log files
    """
    # Remove default handler
    logger.remove()

    # Console handler
    logger.add(
        sys.stderr,
        level=log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{module}</cyan>:<cyan>{function}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # File handler — daily rotation
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    logger.add(
        str(log_path / "bot_{time:YYYY-MM-DD}.log"),
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {module}:{function}:{line} | {message}",
        rotation="00:00",     # New file every midnight
        retention="30 days",  # Keep 30 days of logs
        compression="gz",     # Compress old logs
        encoding="utf-8",
    )

    # Separate error log
    logger.add(
        str(log_path / "errors_{time:YYYY-MM-DD}.log"),
        level="ERROR",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {module}:{function}:{line} | {message}\n{exception}",
        rotation="00:00",
        retention="60 days",
        compression="gz",
        encoding="utf-8",
    )

    logger.info(f"Logger initialized: level={log_level}, dir={log_dir}")
