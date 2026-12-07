"""Monte Carlo resampling of a completed backtest's trade sequence.

Two methods, answering different questions:
  - shuffle:   permute the same trades (no replacement) -> tests path/drawdown
               sequence risk. Final capital, total return, Sharpe, and profit
               factor are mathematically invariant to order (they depend only
               on the *set* of trade PnLs), so only max drawdown varies here.
  - bootstrap: resample with replacement -> additionally tests whether the
               edge itself is robust, or the historical sample got lucky.

All formulas reuse core/metrics/metrics.py exactly (same Sharpe convention:
periods_per_year = number of trades, not calendar-annualized) so Monte Carlo
numbers are directly comparable to the real backtest's reported metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from core.metrics.metrics import profit_factor, sharpe_ratio, total_return


def load_trades_and_capital(trades_csv_path: Path) -> tuple[np.ndarray, float]:
    """Read a trades.csv and recover the initial_capital it was run with.

    initial_capital isn't stored anywhere in saved output, but capital_after
    is a strict running cumulative sum of pnl, so it's recoverable exactly:
    initial_capital = capital_after[0] - pnl[0].
    """
    df = pd.read_csv(trades_csv_path)
    pnl = df["pnl"].to_numpy(dtype=np.float64)
    initial_capital = float(df["capital_after"].iloc[0] - df["pnl"].iloc[0])
    return pnl, initial_capital


def max_drawdown_from_equity(equity: np.ndarray) -> float:
    """(peak - current) / peak, matching engine.py's live peak-to-trough convention."""
    running_max = np.maximum.accumulate(equity)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(running_max > 0, (running_max - equity) / running_max, 0.0)
    return float(np.max(dd))


def max_drawdown_batch(equity_matrix: np.ndarray) -> np.ndarray:
    """Vectorized max_drawdown_from_equity over each row of an (n_sims, n+1) matrix."""
    running_max = np.maximum.accumulate(equity_matrix, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(running_max > 0, (running_max - equity_matrix) / running_max, 0.0)
    return dd.max(axis=1)


def _profit_factor_batch(pnl_matrix: np.ndarray) -> np.ndarray:
    gross_profit = np.where(pnl_matrix > 0, pnl_matrix, 0.0).sum(axis=1)
    gross_loss = np.where(pnl_matrix < 0, -pnl_matrix, 0.0).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pf = np.where(gross_loss == 0, np.where(gross_profit > 0, np.inf, 0.0), gross_profit / gross_loss)
    return pf


def _sharpe_batch(pnl_matrix: np.ndarray, initial_capital: float) -> np.ndarray:
    """Batched equivalent of core.metrics.metrics.sharpe_ratio(pnl/initial_capital, periods_per_year=n)."""
    n = pnl_matrix.shape[1]
    returns = pnl_matrix / initial_capital
    mean = returns.mean(axis=1)
    std = returns.std(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(std == 0, 0.0, mean / std * np.sqrt(n))
    return sharpe


@dataclass
class MCResult:
    method: str  # "bootstrap" or "shuffle"
    equity_matrix: np.ndarray  # (n_sims, n_trades + 1)
    max_drawdown: np.ndarray  # (n_sims,) — meaningful for both methods
    final_capital: np.ndarray | None = None  # bootstrap only (degenerate under shuffle)
    total_return: np.ndarray | None = None  # bootstrap only
    sharpe_ratio: np.ndarray | None = None  # bootstrap only
    profit_factor: np.ndarray | None = None  # bootstrap only


@dataclass
class MCRealValues:
    """Actual backtest's scalar metrics, computed with the exact same formulas."""

    equity: np.ndarray
    max_drawdown: float
    final_capital: float
    total_return: float
    sharpe_ratio: float
    profit_factor: float


def compute_real_values(pnl: np.ndarray, initial_capital: float) -> MCRealValues:
    equity = np.concatenate([[initial_capital], initial_capital + np.cumsum(pnl)])
    final_capital = float(equity[-1])
    n = len(pnl)
    return MCRealValues(
        equity=equity,
        max_drawdown=max_drawdown_from_equity(equity),
        final_capital=final_capital,
        total_return=total_return(final_capital, initial_capital),
        sharpe_ratio=sharpe_ratio(pnl / initial_capital, periods_per_year=n),
        profit_factor=profit_factor(pnl),
    )


def run_bootstrap(
    pnl: np.ndarray, initial_capital: float, n_sims: int, rng: np.random.Generator
) -> MCResult:
    n = len(pnl)
    idx = rng.integers(0, n, size=(n_sims, n))
    sampled = pnl[idx]
    equity = np.concatenate(
        [np.full((n_sims, 1), initial_capital), initial_capital + np.cumsum(sampled, axis=1)],
        axis=1,
    )
    return MCResult(
        method="bootstrap",
        equity_matrix=equity,
        max_drawdown=max_drawdown_batch(equity),
        final_capital=equity[:, -1],
        total_return=(equity[:, -1] - initial_capital) / initial_capital,
        sharpe_ratio=_sharpe_batch(sampled, initial_capital),
        profit_factor=_profit_factor_batch(sampled),
    )


def run_shuffle(
    pnl: np.ndarray, initial_capital: float, n_sims: int, rng: np.random.Generator
) -> MCResult:
    n = len(pnl)
    # Batched permutation trick: argsort of random keys per row gives an
    # independent shuffle per simulation without a Python loop.
    idx = np.argsort(rng.random((n_sims, n)), axis=1)
    sampled = pnl[idx]
    equity = np.concatenate(
        [np.full((n_sims, 1), initial_capital), initial_capital + np.cumsum(sampled, axis=1)],
        axis=1,
    )
    # final_capital/total_return/sharpe/profit_factor are all invariant to
    # order (same multiset of trades every time) -> not computed here.
    return MCResult(
        method="shuffle",
        equity_matrix=equity,
        max_drawdown=max_drawdown_batch(equity),
    )


def percentile_rank(real_value: float, sim_values: np.ndarray) -> float:
    """Where the real result ranks within the simulated distribution, 0-100."""
    if len(sim_values) == 0:
        return float("nan")
    return float((sim_values < real_value).mean() * 100.0)


def percentile_summary(sim_values: np.ndarray, real_value: float) -> dict:
    p5, p25, p50, p75, p95 = np.percentile(sim_values, [5, 25, 50, 75, 95])
    return {
        "p5": float(p5),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "p95": float(p95),
        "real_value": float(real_value),
        "real_percentile_rank": percentile_rank(real_value, sim_values),
    }
