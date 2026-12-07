"""
Draws every chart and overview for a finished rolling-validation run, in one
Python process.

The C++ engine calls this once, after both phases are done. Doing all five
pieces of work here rather than one subprocess per phase matters because
importing pandas + matplotlib costs ~10s on this machine, and that cost is
paid per process, not per chart -- five separate invocations spent ~50s doing
nothing but starting up. The drawing work itself is unchanged.

Covers, when present:
    01_backtest/combined              -> CSVs + charts
    01_backtest                       -> overview/
    02_walk_forward/combined/in_sample     -> CSVs + charts
    02_walk_forward/combined/out_of_sample -> CSVs + charts (OOS naming)
    02_walk_forward                   -> overview/

Usage:
    python core/rolling/generate_rolling_reports.py <ROLLING_ROOT> <LABEL>

ROLLING_ROOT is …/rolling_validation/<LABEL>.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import core.reporting.winlong  # noqa: F401 -- patches savefig/to_csv for Windows long paths on import
from core.reporting.combined_outputs import write_combined_outputs
from core.rolling.window_overview import generate_phase_overviews


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python core/rolling/generate_rolling_reports.py <ROLLING_ROOT> <LABEL>")

    root = Path(sys.argv[1])
    label = sys.argv[2]
    if not root.is_dir():
        raise SystemExit(f"No such rolling run directory: {root}")

    backtest_dir = root / "01_backtest"
    wf_dir = root / "02_walk_forward"

    # (combined directory, out_of_sample) — skipped quietly when absent, since a
    # run with no windows in a phase writes nothing there.
    combined_targets = [
        (backtest_dir / "combined", False),
        (wf_dir / "combined" / "in_sample", False),
        (wf_dir / "combined" / "out_of_sample", True),
    ]
    for base_dir, out_of_sample in combined_targets:
        if base_dir.is_dir():
            print(f"\n--- {base_dir} ---")
            write_combined_outputs(base_dir, label, out_of_sample)

    for phase_dir, phase in ((backtest_dir, "backtest"), (wf_dir, "walk_forward")):
        if (phase_dir / "summary_by_window.csv").exists():
            print(f"\n--- overview: {phase_dir} ---")
            generate_phase_overviews(phase_dir, label, phase)

    print(f"\nAll rolling reports written under {root}")


if __name__ == "__main__":
    main()
