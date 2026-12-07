"""
Monte Carlo analysis on a completed SINGLE-SYMBOL backtest -- the C++
equivalent counterpart is 10_single_symbol_backtest_cli.exe. For the portfolio (shared
account) equivalent, see 05_multi_monte_carlo.py instead.

Reads the trades.csv already written by 10_single_symbol_backtest_cli.exe -- does not re-run
any simulation. Resamples the trade sequence n_sims times two ways (bootstrap
with replacement, and order-shuffle) to show how much of the result depends
on luck vs a robust edge.

Usage:
    python scripts/11_single_symbol_monte_carlo.py <SYMBOL>   # just that symbol
    python scripts/11_single_symbol_monte_carlo.py            # every symbol with a completed backtest

Results: {output_root}/{strategy_name}/Monte Carlo Analysis/standard/<SYMBOL>/<phase>/
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.reporting.winlong  # noqa: F401 -- patches savefig/to_csv for Windows long paths on import
from core.analysis.monte_carlo_paths import list_standard_symbols
from core.analysis.monte_carlo_runner import run_for_label
from core.config.config_loader import get_monte_carlo_n_sims, get_monte_carlo_seed


def main() -> None:
    cli_symbol = sys.argv[1] if len(sys.argv) > 1 else None
    n_sims = get_monte_carlo_n_sims()
    seed = get_monte_carlo_seed()

    if cli_symbol:
        symbols = [cli_symbol]
    else:
        symbols = list_standard_symbols()
        if not symbols:
            print("No standard backtests found -- run 10_single_symbol_backtest_cli.exe first.")
            return

    ran_any = False
    for symbol in symbols:
        print(f"\n{'=' * 60}\nMonte Carlo: {symbol}\n{'=' * 60}")
        if run_for_label(symbol, n_sims, seed):
            ran_any = True
        else:
            print(f"  No completed backtest found for {symbol} -- skipping.")

    if not ran_any:
        print("\nNothing to analyze -- run 10_single_symbol_backtest_cli.exe first.")


if __name__ == "__main__":
    main()
