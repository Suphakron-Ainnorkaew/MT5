"""
Telegram Bot — sends beautifully formatted trading signals
to a Telegram chat/channel.
"""

import requests
from loguru import logger

from models.signal_generator import TradeSignal


class TelegramAlert:
    """Send trading signals and notifications via Telegram Bot API."""

    BASE_URL = "https://api.telegram.org/bot{token}"

    def __init__(self, bot_token: str, chat_id: str):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.api_url = self.BASE_URL.format(token=bot_token)

        if not bot_token or not chat_id:
            logger.warning("Telegram not configured — signals will only be logged")
            self.enabled = False
        else:
            self.enabled = True
            logger.info("TelegramAlert initialized")

    # ────────────────────────────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────────────────────────────

    def send_signal(self, signal: TradeSignal, lot_info: dict = None) -> bool:
        """Send a formatted trading signal to Telegram."""
        message = self._format_signal(signal, lot_info)
        return self._send_message(message)

    def send_text(self, text: str) -> bool:
        """Send a plain text message."""
        return self._send_message(text)

    def send_daily_summary(self, stats: dict) -> bool:
        """Send a daily performance summary."""
        message = self._format_daily_summary(stats)
        return self._send_message(message)

    # ────────────────────────────────────────────────────────────────
    # Message Formatting
    # ────────────────────────────────────────────────────────────────

    @staticmethod
    def _format_signal(signal: TradeSignal, lot_info: dict = None) -> str:
        """Create a rich Telegram message for a trade signal."""
        # Direction emoji and color
        if signal.action == "BUY":
            emoji = "🟢"
            direction = "BUY (ซื้อ)"
            tp_label = f"+{abs(signal.tp - signal.entry_price) / 0.01:.0f} pips"
            sl_label = f"-{abs(signal.entry_price - signal.sl) / 0.01:.0f} pips"
        else:
            emoji = "🔴"
            direction = "SELL (ขาย)"
            tp_label = f"+{abs(signal.entry_price - signal.tp) / 0.01:.0f} pips"
            sl_label = f"-{abs(signal.sl - signal.entry_price) / 0.01:.0f} pips"

        # Confidence bar
        conf_pct = int(signal.confidence * 100)
        filled = conf_pct // 10
        bar = "█" * filled + "░" * (10 - filled)

        msg = (
            f"{emoji} *{direction} — USD/JPY*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📍 *Entry:* `{signal.entry_price:.3f}`\n"
            f"🎯 *TP:* `{signal.tp:.3f}` ({tp_label})\n"
            f"🛑 *SL:* `{signal.sl:.3f}` ({sl_label})\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📊 *Confidence:* {conf_pct}% {bar}\n"
            f"⚖️ *R:R =* 1:{signal.risk_reward:.1f}\n"
            f"📐 *ATR(14):* {signal.atr:.4f}\n"
            f"⏰ *Time:* {signal.datetime} ({signal.timeframe})\n"
        )

        if lot_info:
            msg += (
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"💰 *Suggested Lot:* {lot_info['lot_size']}\n"
                f"💵 *Risk:* ${lot_info['risk_amount']:.2f} ({lot_info['risk_percent']:.1f}%)\n"
            )

        if signal.reason:
            msg += (
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"💡 *Reason:* {signal.reason}\n"
            )

        msg += "\n⚠️ _ตัดสินใจก่อนเทรดเสมอ — AI เป็นเพียงเครื่องมือช่วย_"

        return msg

    @staticmethod
    def _format_daily_summary(stats: dict) -> str:
        """Format daily performance summary."""
        total = stats.get("total_signals", 0)
        wins = stats.get("wins", 0)
        losses = stats.get("losses", 0)
        win_rate = (wins / total * 100) if total > 0 else 0
        total_pips = stats.get("total_pips", 0)

        emoji = "📈" if total_pips >= 0 else "📉"

        return (
            f"📋 *Daily Summary — USD/JPY*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📊 Signals: {total}\n"
            f"✅ Wins: {wins} | ❌ Losses: {losses}\n"
            f"🎯 Win Rate: {win_rate:.1f}%\n"
            f"{emoji} Total Pips: {total_pips:+.1f}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"⏰ {stats.get('date', 'Today')}"
        )

    # ────────────────────────────────────────────────────────────────
    # Transport
    # ────────────────────────────────────────────────────────────────

    def _send_message(self, text: str) -> bool:
        """Send a message via Telegram Bot API."""
        if not self.enabled:
            logger.info(f"[Telegram Disabled] Would send:\n{text}")
            return False

        try:
            response = requests.post(
                f"{self.api_url}/sendMessage",
                json={
                    "chat_id": self.chat_id,
                    "text": text,
                    "parse_mode": "Markdown",
                    "disable_web_page_preview": True,
                },
                timeout=10,
            )
            response.raise_for_status()
            logger.info("Telegram message sent successfully")
            return True
        except requests.RequestException as e:
            logger.error(f"Telegram send failed: {e}")
            return False
