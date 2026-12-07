"""Shared driver logic behind scripts/11_single_symbol_monte_carlo.py (single-symbol)
and scripts/05_multi_monte_carlo.py (portfolio) -- both are thin
entry points that call run_for_label() here with a different label. Library
code, not a runnable script itself; lives under core/ like every other
support module (see core/analysis/monte_carlo.py etc.).
"""

from __future__ import annotations

from core.analysis.monte_carlo import load_trades_and_capital
from core.analysis.monte_carlo_paths import (
    find_in_sample_dir,
    find_out_of_sample_dir,
    mc_output_dir_for,
    standard_root,
)
from core.analysis.monte_carlo_plots import run_monte_carlo_for_phase


def run_for_label(label: str, n_sims: int, seed: int | None) -> bool:
    """Runs Monte Carlo analysis for every completed phase under this label
    (in-sample/backtest, out-of-sample). Returns True if at least one phase
    was found and analyzed.
    """
    root = standard_root() / label
    found_any = False

    is_dir = find_in_sample_dir(root)
    if is_dir is not None:
        pnl, initial_capital = load_trades_and_capital(is_dir / "trades.csv")
        out_dir = mc_output_dir_for(is_dir)
        # Python's original always passes title_suffix="In-Sample" here, even
        # for a plain full-history "backtest" folder with no actual train/test
        # split -- a mislabeling bug, not a calculation. Only label it
        # "In-Sample" when it actually is, matching generate_charts.py's
        # convention (no suffix for the walk-forward-disabled "backtest" phase).
        run_monte_carlo_for_phase(
            pnl, initial_capital, label, out_dir, n_sims=n_sims, seed=seed,
            title_suffix="In-Sample" if is_dir.name == "in_sample" else "",
        )
        found_any = True

    oos_dir = find_out_of_sample_dir(root)
    if oos_dir is not None:
        pnl, initial_capital = load_trades_and_capital(oos_dir / "trades_out_of_sample.csv")
        out_dir = mc_output_dir_for(oos_dir)
        run_monte_carlo_for_phase(
            pnl, initial_capital, label, out_dir, n_sims=n_sims, seed=seed, title_suffix="Out-of-Sample"
        )
        found_any = True

    return found_any
