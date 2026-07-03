"""
Backtest Engine — simulates the signal generation pipeline against
historical data to evaluate strategy performance.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

from models.signal_generator import TradeSignal


@dataclass
class BacktestResult:
    """Aggregated backtest results."""
    total_signals: int = 0
    wins: int = 0
    losses: int = 0
    total_pips: float = 0.0
    max_drawdown_pips: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win_pips: float = 0.0
    avg_loss_pips: float = 0.0
    sharpe_ratio: float = 0.0
    trades: list = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"\n{'='*50}\n"
            f"  BACKTEST RESULTS\n"
            f"{'='*50}\n"
            f"  Total Signals:   {self.total_signals}\n"
            f"  Wins:            {self.wins}\n"
            f"  Losses:          {self.losses}\n"
            f"  Win Rate:        {self.win_rate:.1f}%\n"
            f"  Total Pips:      {self.total_pips:+.1f}\n"
            f"  Avg Win:         {self.avg_win_pips:+.1f} pips\n"
            f"  Avg Loss:        {self.avg_loss_pips:.1f} pips\n"
            f"  Profit Factor:   {self.profit_factor:.2f}\n"
            f"  Max Drawdown:    {self.max_drawdown_pips:.1f} pips\n"
            f"  Sharpe Ratio:    {self.sharpe_ratio:.2f}\n"
            f"{'='*50}"
        )


class BacktestEngine:
    """
    Walk-forward backtest engine.

    For each signal, checks if TP or SL was hit first
    by scanning subsequent bars.
    """

    def __init__(self, max_bars_to_hold: int = 50):
        self.max_bars_to_hold = max_bars_to_hold

    def run(
        self,
        signals: list[TradeSignal],
        price_data: pd.DataFrame,
    ) -> BacktestResult:
        """
        Simulate trades for a list of signals against price data.

        Parameters
        ----------
        signals : list of TradeSignal
        price_data : pd.DataFrame with DatetimeIndex and columns [high, low, close]

        Returns
        -------
        BacktestResult
        """
        result = BacktestResult()
        pnl_list = []

        for signal in signals:
            trade_result = self._simulate_trade(signal, price_data)
            if trade_result is None:
                continue

            result.total_signals += 1
            pnl_pips = trade_result["pnl_pips"]
            pnl_list.append(pnl_pips)

            if pnl_pips > 0:
                result.wins += 1
            else:
                result.losses += 1

            result.total_pips += pnl_pips
            result.trades.append(trade_result)

        # Calculate metrics
        if result.total_signals > 0:
            result.win_rate = (result.wins / result.total_signals) * 100

            win_pips = [p for p in pnl_list if p > 0]
            loss_pips = [abs(p) for p in pnl_list if p < 0]

            result.avg_win_pips = np.mean(win_pips) if win_pips else 0
            result.avg_loss_pips = np.mean(loss_pips) if loss_pips else 0

            total_wins = sum(win_pips) if win_pips else 0
            total_losses = sum(loss_pips) if loss_pips else 1
            result.profit_factor = total_wins / total_losses if total_losses > 0 else 0

            # Max drawdown
            cumulative = np.cumsum(pnl_list)
            peak = np.maximum.accumulate(cumulative)
            drawdown = peak - cumulative
            result.max_drawdown_pips = float(np.max(drawdown)) if len(drawdown) > 0 else 0

            # Sharpe ratio (simplified, annualized)
            if len(pnl_list) > 1:
                returns = np.array(pnl_list)
                result.sharpe_ratio = float(
                    np.mean(returns) / np.std(returns) * np.sqrt(252)
                ) if np.std(returns) > 0 else 0

        logger.info(result.summary())
        return result

    def _simulate_trade(
        self,
        signal: TradeSignal,
        price_data: pd.DataFrame,
    ) -> Optional[dict]:
        """
        Simulate a single trade: check if TP or SL is hit first.
        """
        # Find the bar index for signal datetime
        try:
            signal_dt = pd.to_datetime(signal.datetime)
            # Find the next bar after signal
            future_bars = price_data[price_data.index > signal_dt]
        except Exception:
            # If exact match fails, use iloc approach
            return None

        if future_bars.empty:
            return None

        entry = signal.entry_price
        tp = signal.tp
        sl = signal.sl
        is_buy = signal.action == "BUY"

        # Scan future bars
        for i, (dt, bar) in enumerate(future_bars.iterrows()):
            if i >= self.max_bars_to_hold:
                # Timeout — close at current price
                pnl = (bar["close"] - entry) if is_buy else (entry - bar["close"])
                pnl_pips = pnl / 0.01
                return {
                    "signal": signal.to_dict(),
                    "exit_price": bar["close"],
                    "exit_time": str(dt),
                    "exit_reason": "TIMEOUT",
                    "pnl_pips": round(pnl_pips, 1),
                    "bars_held": i + 1,
                }

            if is_buy:
                # Check SL first (conservative)
                if bar["low"] <= sl:
                    pnl_pips = (sl - entry) / 0.01
                    return {
                        "signal": signal.to_dict(),
                        "exit_price": sl,
                        "exit_time": str(dt),
                        "exit_reason": "SL",
                        "pnl_pips": round(pnl_pips, 1),
                        "bars_held": i + 1,
                    }
                if bar["high"] >= tp:
                    pnl_pips = (tp - entry) / 0.01
                    return {
                        "signal": signal.to_dict(),
                        "exit_price": tp,
                        "exit_time": str(dt),
                        "exit_reason": "TP",
                        "pnl_pips": round(pnl_pips, 1),
                        "bars_held": i + 1,
                    }
            else:
                # SELL: SL is above entry, TP is below
                if bar["high"] >= sl:
                    pnl_pips = (entry - sl) / 0.01
                    return {
                        "signal": signal.to_dict(),
                        "exit_price": sl,
                        "exit_time": str(dt),
                        "exit_reason": "SL",
                        "pnl_pips": round(pnl_pips, 1),
                        "bars_held": i + 1,
                    }
                if bar["low"] <= tp:
                    pnl_pips = (entry - tp) / 0.01
                    return {
                        "signal": signal.to_dict(),
                        "exit_price": tp,
                        "exit_time": str(dt),
                        "exit_reason": "TP",
                        "pnl_pips": round(pnl_pips, 1),
                        "bars_held": i + 1,
                    }

        # Ran out of data
        return None
