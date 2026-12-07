"""
Monte Carlo analysis on a completed PORTFOLIO (shared-account) backtest --
the C++ equivalent counterpart is 03_multi_backtest_cli.exe. For the
single-symbol equivalent, see 11_single_symbol_monte_carlo.py instead.

Reads the trades.csv already written by 03_multi_backtest_cli.exe -- does
not re-run any simulation. Resamples the pooled trade sequence n_sims times
two ways (bootstrap with replacement, and order-shuffle) to show how much of
the combined-account result depends on luck vs a robust edge.

Usage:
    python scripts/05_multi_monte_carlo.py

Results: {output_root}/{strategy_name}/Monte Carlo Analysis/standard/MULTI_BACKTEST/<phase>/
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.reporting.winlong  # noqa: F401 -- patches savefig/to_csv for Windows long paths on import
from core.analysis.monte_carlo_runner import run_for_label
from core.config.config_loader import get_monte_carlo_n_sims, get_monte_carlo_seed

LABEL = "MULTI_BACKTEST"


def main() -> None:
    n_sims = get_monte_carlo_n_sims()
    seed = get_monte_carlo_seed()

    print(f"\n{'=' * 60}\nMonte Carlo: {LABEL}\n{'=' * 60}")
    if not run_for_label(LABEL, n_sims, seed):
        print(f"No completed portfolio backtest found -- run 03_multi_backtest_cli.exe first.")


if __name__ == "__main__":
    main()
