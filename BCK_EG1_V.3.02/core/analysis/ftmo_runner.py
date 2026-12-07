"""Shared driver behind scripts/08_ftmo_stages_and_payouts.py -- mirrors
core/analysis/monte_carlo_runner.py's shape but for the FTMO analysis.
Portfolio (multi-symbol) only: there's no single-symbol entry point, matching
the requirement that FTMO simulation only applies to the shared account.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.analysis.ftmo_paths import (
    find_in_sample_dir,
    find_out_of_sample_dir,
    find_rolling_backtest_combined,
    find_rolling_walk_forward_oos_combined,
    ftmo_output_dir_for,
    ftmo_rolling_output_dir_for,
    standard_root,
)
from core.analysis.ftmo_rules import FtmoConfig
from core.analysis.ftmo_simulator import DayBlocks, build_daily_blocks
from core.reporting.parallel_charts import Task, _call


def _load_blocks(trades_csv_path: Path, window_id_col: str | None = None) -> DayBlocks:
    """Reads date/pnl (+ window_id, when the source is a rolling-validation
    combined file -- see ftmo_simulator.py module docstring point 6) straight
    from the trades file and recovers initial_capital the same way
    core.analysis.monte_carlo.load_trades_and_capital does
    (capital_after[0] - pnl[0]) -- one read, no duplicated I/O."""
    cols = ["date", "pnl", "capital_after"] + ([window_id_col] if window_id_col else [])
    df = pd.read_csv(trades_csv_path, usecols=cols)
    initial_capital = float(df["capital_after"].iloc[0] - df["pnl"].iloc[0])
    keep = ["date", "pnl"] + ([window_id_col] if window_id_col else [])
    return build_daily_blocks(df[keep], initial_capital, window_id_col=window_id_col)


_RUN_PHASE = ("core.analysis.ftmo_plots", "run_ftmo_for_phase")


def _load_equity_inputs(trades_csv_path: Path, window_id_col: str | None = None):
    """The trades with their open-profit paths and entry/exit times, for the equity-aware analysis, plus the initial
    capital. (None, None) for a trades file written before those columns existed."""
    wanted = {"pnl", "capital_after", "actual_entry_time", "actual_exit_time", "open_pnl_path"} | ({window_id_col} if window_id_col else set())
    df = pd.read_csv(trades_csv_path, usecols=lambda c: c in wanted)
    if not {"pnl", "capital_after", "actual_entry_time", "actual_exit_time", "open_pnl_path"} <= set(df.columns) or df.empty:
        return None, None
    return df, float(df["capital_after"].iloc[0] - df["pnl"].iloc[0])


def _phase_task(blocks: DayBlocks, label: str, out_dir: Path, cfg: FtmoConfig, title_suffix: str,
                trades_csv: Path | None = None, window_id_col: str | None = None) -> Task:
    kwargs = {"title_suffix": title_suffix}
    if trades_csv is not None:
        trades, initial = _load_equity_inputs(trades_csv, window_id_col)
        if trades is not None:
            kwargs.update(equity_trades=trades, initial_capital=initial, window_id_col=window_id_col)
    return Task(*_RUN_PHASE, (blocks, label, out_dir, cfg), kwargs)


def label_jobs(label: str, cfg: FtmoConfig, mode_dir_name: str = "standard") -> list[Task]:
    """One job per completed phase under this label (in-sample/backtest, out-of-sample). mode_dir_name defaults to
    the plain baseline ("standard"); pass "standard_iceberg" to analyze the iceberg-mode backtest instead -- see
    ftmo_paths.py's module docstring. Empty if no phase has been run."""
    root = standard_root(mode_dir_name) / label
    mode_tag = "Iceberg" if mode_dir_name != "standard" else ""
    jobs: list[Task] = []

    is_dir = find_in_sample_dir(root)
    if is_dir is not None:
        title_suffix = " ".join(p for p in (("In-Sample" if is_dir.name == "in_sample" else ""), mode_tag) if p)
        jobs.append(_phase_task(_load_blocks(is_dir / "trades.csv"), label, ftmo_output_dir_for(is_dir, mode_dir_name), cfg, title_suffix,
                                trades_csv=is_dir / "trades.csv"))

    oos_dir = find_out_of_sample_dir(root)
    if oos_dir is not None:
        title_suffix = " ".join(p for p in ("Out-of-Sample", mode_tag) if p)
        jobs.append(_phase_task(_load_blocks(oos_dir / "trades_out_of_sample.csv"), label, ftmo_output_dir_for(oos_dir, mode_dir_name), cfg, title_suffix,
                                trades_csv=oos_dir / "trades_out_of_sample.csv"))
    return jobs


def rolling_jobs(cfg: FtmoConfig) -> list[Task]:
    """One job per rolling-validation combined file found: the stronger source (ftmo_simulator.py module docstring
    point 6) -- multiple independent walk-forward windows, window-aware calendar gaps so a window seam is never
    mistaken for a real trading silence. Empty if none was found."""
    label = "MULTI_ROLLING_VALIDATION"
    jobs: list[Task] = []

    bt_path = find_rolling_backtest_combined()
    if bt_path is not None:
        jobs.append(_phase_task(_load_blocks(bt_path, window_id_col="window_id"), label, ftmo_rolling_output_dir_for("01_backtest"),
                                cfg, "Rolling 01 Backtest all windows", trades_csv=bt_path, window_id_col="window_id"))

    oos_path = find_rolling_walk_forward_oos_combined()
    if oos_path is not None:
        jobs.append(_phase_task(_load_blocks(oos_path, window_id_col="window_id"), label,
                                ftmo_rolling_output_dir_for("02_walk_forward_out_of_sample"), cfg,
                                "Rolling 02 Walk Forward Out of Sample all windows", trades_csv=oos_path, window_id_col="window_id"))
    return jobs


def _run_jobs(jobs: list[Task]) -> bool:
    for job in jobs:
        _call(job)
    return bool(jobs)


def run_for_label(label: str, cfg: FtmoConfig, mode_dir_name: str = "standard") -> bool:
    """Runs the FTMO analysis for every completed phase under this label, one after another. Returns True if at
    least one phase was found and analyzed. (scripts/08 runs the same jobs on several cores.)"""
    return _run_jobs(label_jobs(label, cfg, mode_dir_name))


def run_for_rolling(cfg: FtmoConfig) -> bool:
    """Runs the FTMO analysis against the rolling-validation combined files, one after another. Returns True if at
    least one combined file was found."""
    return _run_jobs(rolling_jobs(cfg))
