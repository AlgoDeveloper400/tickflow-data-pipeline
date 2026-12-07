"""Metrics helpers for rolling-validation combined outputs.

Ported unmodified (minus tag_trades/metrics_row, which live on the C++ side
now) from the Python engine's core/metrics/rolling_metrics.py in
the earlier version. The C++ engine writes each rolling window's tagged trades and
stitches them into combined/csv/all_windows.csv; this module is what
core/reporting/generate_charts.py uses to turn that stitched file into the phase's
trades.csv/summary.csv, exactly like Python's save_phase_main_outputs() did.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.config.config_loader import get_trading_params

# Columns tag_trades() adds on the C++ side. save_main_style_outputs() strips
# them before writing trades.csv so the file matches a plain backtest's layout.
_ROLLING_META = frozenset({
    "window_id", "window_start", "window_end", "phase", "period",
    "calendar_start", "calendar_end", "signal_days", "anchored",
    "is_start", "is_end", "oos_start", "oos_end", "portfolio", "portfolio_window",
})


def engine_trades(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Drop the rolling-window tag columns, leaving a plain trades frame."""
    if trades_df.empty:
        return trades_df
    drop = [c for c in trades_df.columns if c in _ROLLING_META]
    return trades_df.drop(columns=drop, errors="ignore")


def _win_loss_profile(pnl: np.ndarray) -> dict[str, float]:
    if len(pnl) == 0:
        return {"win_rate": 0.0, "loss_rate": 0.0, "avg_win_pnl": 0.0, "avg_loss_pnl": 0.0}
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    win_rate = float(len(wins) / len(pnl))
    return {
        "win_rate": win_rate,
        "loss_rate": float(1.0 - win_rate),
        "avg_win_pnl": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss_pnl": float(losses.mean()) if len(losses) else 0.0,
    }


def metrics_from_trades(trades_df: pd.DataFrame) -> dict:
    from core.metrics.metrics import compute_all_metrics, win_rate as calc_win_rate

    initial = float(get_trading_params().get("initial_capital", 10000.0))
    if trades_df.empty:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "loss_rate": 0.0,
            "avg_win_pnl": 0.0,
            "avg_loss_pnl": 0.0,
            "net_pnl": 0.0,
            "final_capital": initial,
            "profit_factor": 0.0,
            "total_return": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "max_drawdown_duration_days": 0,
            "ulcer_index": 0.0,
            "skewness": 0.0,
            "excess_kurtosis": 0.0,
            "value_at_risk_95": 0.0,
            "conditional_value_at_risk_95": 0.0,
            "stopped_early": False,
            "stop_reason": "",
        }
    comp = compute_all_metrics(trades_df, initial)
    pnl = trades_df["pnl"].to_numpy(dtype="float64")
    profile = _win_loss_profile(pnl)
    return {
        **comp,
        **profile,
        "total_trades": len(trades_df),
        "win_rate": calc_win_rate(pnl),
        "net_pnl": float(pnl.sum()),
        "final_capital": float(trades_df["capital_after"].iloc[-1]),
        "stopped_early": False,
        "stop_reason": "",
    }
