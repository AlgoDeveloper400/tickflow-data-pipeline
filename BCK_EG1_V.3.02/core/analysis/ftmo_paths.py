"""Path resolution for the FTMO analysis script -- deliberately a near-copy
of core/analysis/monte_carlo_paths.py (same tiny amount of logic duplicated
rather than risking a shared-helper refactor touching the Monte Carlo path
module other scripts already depend on). Same rule: every path nests under
{output_root}/{strategy_name}/... using WHATEVER strategy_name is currently
set in config.json, so this works for any strategy the user has selected,
same as the Monte Carlo script -- nothing here is specific to one strategy.

    {output_root}/{strategy_name}/standard/MULTI_BACKTEST/in_sample/trades.csv          (walk_forward.enabled: true)
    {output_root}/{strategy_name}/standard/MULTI_BACKTEST/backtest/trades.csv           (walk_forward.enabled: false)
    {output_root}/{strategy_name}/standard/MULTI_BACKTEST/out_of_sample/trades_out_of_sample.csv
and mirrors it into a sibling "FTMO Stages And Payouts" tree, same shape.

standard_root()/ftmo_output_dir_for() take an optional mode_dir_name so the
same resolution also works against "standard_iceberg" (core::execution::
iceberg_mode_suffix's output folder) -- FTMO's iceberg-mode source, run
alongside the plain baseline, not instead of it. Rolling validation has no
iceberg-mode counterpart (core/rolling/rolling_output.cpp only branches on
coin-flip mode), so rolling_root() below stays baseline-only.

Also resolves the ROLLING VALIDATION combined multi-window files (added
2026-09-24, see ftmo_simulator.py module docstring point 6):
    {output_root}/{strategy_name}/rolling_validation/MULTI_ROLLING_VALIDATION/01_backtest/combined/csv/all_windows.csv
    {output_root}/{strategy_name}/rolling_validation/MULTI_ROLLING_VALIDATION/02_walk_forward/combined/out_of_sample/csv/all_windows.csv
mirrored into "FTMO Stages And Payouts/rolling_validation/MULTI_ROLLING_VALIDATION/<phase>/".
These carry a "window_id" column (unlike the plain standard-backtest files
above) -- always load them with build_daily_blocks(..., window_id_col="window_id").

Portfolio (multi-symbol) only -- there is deliberately no single-symbol
equivalent of this path module, so that FTMO
simulation only makes sense for the shared multi-asset account.
"""

from __future__ import annotations

from pathlib import Path

from core.config.config_loader import get_strategy_output_root

_FTMO_ROOT_NAME = "FTMO Stages And Payouts"
_MULTI_BACKTEST_NAME = "MULTI_BACKTEST"
_MULTI_ROLLING_NAME = "MULTI_ROLLING_VALIDATION"


def _strategy_root() -> Path:
    return get_strategy_output_root()


def standard_root(mode_dir_name: str = "standard") -> Path:
    """mode_dir_name lets callers point at a sibling tree instead of the
    plain baseline -- e.g. "standard_iceberg" (core::execution::
    iceberg_mode_suffix's own output folder) so FTMO can also analyze the
    iceberg-mode backtest, not just the iceberg-off baseline."""
    return _strategy_root() / mode_dir_name


def find_in_sample_dir(root: Path) -> Path | None:
    for name in ("in_sample", "backtest"):
        d = root / name
        if (d / "trades.csv").exists():
            return d
    return None


def find_out_of_sample_dir(root: Path) -> Path | None:
    d = root / "out_of_sample"
    return d if (d / "trades_out_of_sample.csv").exists() else None


def ftmo_output_dir_for(source_phase_dir: Path, mode_dir_name: str = "standard") -> Path:
    """Maps a <mode_dir_name>/... phase dir to its
    FTMO Stages And Payouts/<mode_dir_name>/... mirror."""
    root = standard_root(mode_dir_name)
    relative = source_phase_dir.relative_to(root)
    return _strategy_root() / _FTMO_ROOT_NAME / mode_dir_name / relative


def rolling_root() -> Path:
    return _strategy_root() / "rolling_validation" / _MULTI_ROLLING_NAME


def find_rolling_backtest_combined() -> Path | None:
    """The rolling-validation Phase 1 (100% of every window, no IS/OOS split)
    combined file -- the rolling-validation analogue of the standard
    backtest's "backtest"/"in_sample" phase."""
    p = rolling_root() / "01_backtest" / "combined" / "csv" / "all_windows.csv"
    return p if p.exists() else None


def find_rolling_walk_forward_oos_combined() -> Path | None:
    """The rolling-validation Phase 2 out-of-sample combined file -- every
    window's genuinely held-out slice, stitched together. The single
    strongest source this module can bootstrap from."""
    p = rolling_root() / "02_walk_forward" / "combined" / "out_of_sample" / "csv" / "all_windows.csv"
    return p if p.exists() else None


def ftmo_rolling_output_dir_for(phase_name: str) -> Path:
    return _strategy_root() / _FTMO_ROOT_NAME / "rolling_validation" / _MULTI_ROLLING_NAME / phase_name
