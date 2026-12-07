"""
Draws the cross-window overview (assessment CSV + per-window charts) for one
rolling-validation phase.

Same split as generate_charts.py: the C++ engine
(12_single_symbol_rolling_validation_cli.exe / 04_multi_rolling_validation_cli.exe) runs the
windows and writes summary_by_window.csv; this reads that file and produces
the overview/ folder the Python engine's generate_phase_overviews() did.
core/rolling/window_overview.py is copied unmodified from the earlier Python engine --
it only ever needed summary_by_window.csv, which the C++ side already writes
with every column it reads.

Usage:
    python core/rolling/generate_overview.py <PHASE_DIR> <LABEL> <backtest|walk_forward>

PHASE_DIR is a rolling phase directory (…/rolling_validation/<LABEL>/01_backtest
or …/02_walk_forward). Outputs land in <PHASE_DIR>/overview/{csv,charts}/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.rolling.window_overview import generate_phase_overviews


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(
            "Usage: python core/rolling/generate_overview.py <PHASE_DIR> <LABEL> <backtest|walk_forward>"
        )

    phase_dir = Path(sys.argv[1])
    label = sys.argv[2]
    phase = sys.argv[3]

    if phase not in ("backtest", "walk_forward"):
        raise SystemExit(f"PHASE must be 'backtest' or 'walk_forward', got {phase!r}.")

    summary = phase_dir / "summary_by_window.csv"
    if not summary.exists():
        print(f"No summary_by_window.csv at {summary} -- nothing to summarise.")
        return

    generate_phase_overviews(phase_dir, label, phase)
    print(f"\nOverview written under {phase_dir / 'overview'}")


if __name__ == "__main__":
    main()
