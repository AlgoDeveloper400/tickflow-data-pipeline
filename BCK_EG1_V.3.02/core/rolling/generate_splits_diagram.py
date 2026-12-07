"""
Draws rolling_validation_splits.png — the explainer diagram showing how a
signal count is chunked into windows and each window split into IS / OOS.

This is a standalone illustration, not part of any run: it visualises the
planning rules for a given total signal count (default 668), so it does not
read or depend on any backtest output. Ported from the earlier Python engine, where it
was likewise a manually-run utility that no pipeline called.

Usage:
    python core/rolling/generate_splits_diagram.py [TOTAL_SIGNALS] [OUTPUT_PATH]

With no arguments it writes rolling_validation_splits.png at the engine root,
exactly like the old engine did.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.rolling.splits_diagram import EXAMPLE_TOTAL, OUTPUT, generate_splits_diagram


def main() -> None:
    total = EXAMPLE_TOTAL
    output = OUTPUT

    if len(sys.argv) > 1:
        try:
            total = int(sys.argv[1])
        except ValueError:
            raise SystemExit(f"TOTAL_SIGNALS must be an integer, got {sys.argv[1]!r}.")
        if total < 1:
            raise SystemExit("TOTAL_SIGNALS must be at least 1.")
    if len(sys.argv) > 2:
        output = Path(sys.argv[2])

    path = generate_splits_diagram(total, output)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
