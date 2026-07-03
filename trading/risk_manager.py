"""
Risk Manager — calculates position sizing, validates risk parameters,
and provides lot-size suggestions for manual trading.
"""

from loguru import logger


class RiskManager:
    """
    Provides risk calculations for manual trading decisions.
    All suggestions are informational — the user executes trades manually.
    """

    def __init__(
        self,
        balance: float = 10_000.0,
        risk_per_trade: float = 0.01,
        max_daily_signals: int = 10,
        pip_value_per_lot: float = 6.5,  # Approx for USD/JPY with 1 standard lot
    ):
        self.balance = balance
        self.risk_per_trade = risk_per_trade
        self.max_daily_signals = max_daily_signals
        self.pip_value_per_lot = pip_value_per_lot

        logger.info(
            f"RiskManager: balance=${balance:,.0f}, "
            f"risk={risk_per_trade:.1%}/trade, "
            f"max_signals={max_daily_signals}/day"
        )

    def calculate_lot_size(
        self,
        entry_price: float,
        sl_price: float,
    ) -> dict:
        """
        Calculate suggested lot size based on risk parameters.

        Parameters
        ----------
        entry_price : float
        sl_price : float

        Returns
        -------
        dict with lot_size, risk_amount, sl_pips, etc.
        """
        # Calculate SL distance in pips (JPY pairs: 1 pip = 0.01)
        sl_pips = abs(entry_price - sl_price) / 0.01

        if sl_pips == 0:
            logger.warning("SL distance is zero, cannot calculate lot size")
            return {"lot_size": 0.01, "sl_pips": 0, "risk_amount": 0}

        # Risk amount in account currency
        risk_amount = self.balance * self.risk_per_trade

        # Lot size = Risk Amount / (SL in pips × Pip value per lot)
        lot_size = risk_amount / (sl_pips * self.pip_value_per_lot)

        # Clamp to reasonable range
        lot_size = max(0.01, min(lot_size, 10.0))
        lot_size = round(lot_size, 2)

        result = {
            "lot_size": lot_size,
            "sl_pips": round(sl_pips, 1),
            "risk_amount": round(risk_amount, 2),
            "risk_percent": self.risk_per_trade * 100,
        }

        logger.debug(
            f"Lot calc: SL={sl_pips:.1f} pips, "
            f"risk=${risk_amount:.2f}, lot={lot_size}"
        )
        return result

    def calculate_tp_sl(
        self,
        entry_price: float,
        atr: float,
        direction: str,
        sl_mult: float = 1.5,
        tp_mult: float = 2.5,
    ) -> dict:
        """
        Calculate TP and SL prices based on ATR.

        Parameters
        ----------
        entry_price : float
        atr : float — ATR(14) value
        direction : str — "BUY" or "SELL"
        sl_mult : float — SL = entry ± (ATR × sl_mult)
        tp_mult : float — TP = entry ± (ATR × tp_mult)

        Returns
        -------
        dict with tp, sl, tp_pips, sl_pips, risk_reward
        """
        sl_distance = atr * sl_mult
        tp_distance = atr * tp_mult

        if direction.upper() == "BUY":
            sl = entry_price - sl_distance
            tp = entry_price + tp_distance
        else:
            sl = entry_price + sl_distance
            tp = entry_price - tp_distance

        sl_pips = sl_distance / 0.01
        tp_pips = tp_distance / 0.01
        rr = tp_pips / sl_pips if sl_pips > 0 else 0

        return {
            "tp": round(tp, 3),
            "sl": round(sl, 3),
            "tp_pips": round(tp_pips, 1),
            "sl_pips": round(sl_pips, 1),
            "risk_reward": round(rr, 2),
        }

    def can_send_signal(self, today_count: int) -> bool:
        """Check if we haven't exceeded daily signal limit."""
        if today_count >= self.max_daily_signals:
            logger.warning(f"Daily signal limit reached ({today_count}/{self.max_daily_signals})")
            return False
        return True
