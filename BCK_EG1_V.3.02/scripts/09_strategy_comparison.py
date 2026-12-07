"""Compares every registered strategy's out-of-sample rolling-validation
performance and writes charts + a ranked insights report.

Reads {output_root}/{strategy}/rolling_validation/{label}/02_walk_forward/
combined/out_of_sample/... for every strategy folder under output_root that
has one (auto-discovered -- no strategy list to maintain here). Writes to
comparisons_root (config.json's paths.comparisons_root).

Usage:
    python scripts/09_strategy_comparison.py [LABEL]

LABEL defaults to MULTI_ROLLING_VALIDATION (the shared-account portfolio
rolling-validation run). Pass a different label to compare a different
rolling-validation run name if you've used one.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.reporting.winlong  # noqa: F401 -- patches savefig/to_csv for Windows long paths on import
from core.config.config_loader import get_paths
from core.comparison.strategy_comparison import DEFAULT_LABEL, run_comparison


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_LABEL
    paths = get_paths()
    results_root = Path(paths["output_root"])
    comparisons_root = Path(paths.get("comparisons_root", str(Path(paths["output_root"]).parent / "Backtest Comparisons")))
    run_comparison(results_root, comparisons_root, label)


if __name__ == "__main__":
    main()
