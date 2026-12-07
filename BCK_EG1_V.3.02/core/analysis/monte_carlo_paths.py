"""Path resolution shared by the Monte Carlo entry script.

Mirrors the C++ CLI's output layout:
    {output_root}/{strategy_name}/standard/<LABEL>/in_sample/trades.csv          (walk_forward.enabled: true)
    {output_root}/{strategy_name}/standard/<LABEL>/backtest/trades.csv           (walk_forward.enabled: false)
    {output_root}/{strategy_name}/standard/<LABEL>/out_of_sample/trades_out_of_sample.csv
and mirrors it into a sibling "Monte Carlo Analysis" tree, same shape.

Ported from core/analysis/monte_carlo_paths.py (Python engine)
— unchanged except using this engine's local core/config/config_loader.py
shim (see that file's docstring) instead of the Python engine's full module.
"""

from __future__ import annotations

from pathlib import Path

from core.config.config_loader import get_strategy_output_root

_MC_ROOT_NAME = "Monte Carlo Analysis"
_MULTI_BACKTEST_NAME = "MULTI_BACKTEST"


def _strategy_root() -> Path:
    return get_strategy_output_root()


def standard_root() -> Path:
    return _strategy_root() / "standard"


def find_in_sample_dir(root: Path) -> Path | None:
    for name in ("in_sample", "backtest"):
        d = root / name
        if (d / "trades.csv").exists():
            return d
    return None


def find_out_of_sample_dir(root: Path) -> Path | None:
    d = root / "out_of_sample"
    return d if (d / "trades_out_of_sample.csv").exists() else None


def mc_output_dir_for(source_phase_dir: Path) -> Path:
    """Map a standard/... phase dir to its Monte Carlo Analysis/standard/... mirror."""
    root = standard_root()
    relative = source_phase_dir.relative_to(root)
    return _strategy_root() / _MC_ROOT_NAME / "standard" / relative


def list_standard_symbols() -> list[str]:
    """Symbols with a standard/<SYMBOL>/ folder, excluding the multi-symbol run."""
    root = standard_root()
    if not root.exists():
        return []
    return sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir() and p.name != _MULTI_BACKTEST_NAME
    )
