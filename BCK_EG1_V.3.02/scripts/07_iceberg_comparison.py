"""Does slicing an order into iceberg fills actually change the trades,
commission or slippage?

Reads a REAL "standard/<label>" run's output tree and its "standard_iceberg"
sibling (see strategies/<name>/config.json's enable_iceberg) and produces
paired-trade comparison charts. Both trees must already exist -- run the same
backtest CLI once with enable_iceberg=false, once with it true, THEN run this.
Deliberately independent of scripts/06_coin_flip_comparison.py (no coin-flip
involved here, by design).

Run it with no arguments for an interactive menu (pick the label from what's
actually on disk):
    python scripts/07_iceberg_comparison.py

Or pass it directly for scripting:
    python scripts/07_iceberg_comparison.py <LABEL>

LABEL is a symbol (e.g. XAUUSD) for a single-symbol run, or "MULTI_BACKTEST"
for a portfolio run. Runs the full comparison separately for every phase
found (in-sample/backtest AND out-of-sample).

Results: {output_root}/{strategy_name}/Iceberg Vs Normal Comparison/<label>/<phase>/
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.reporting.winlong  # noqa: F401 -- patches savefig/to_csv for Windows long paths on import
from core.comparison.iceberg_comparison import compare, discover_labels


def _prompt_choice(prompt: str, options: list[str]) -> str:
    print(f"\n{prompt}")
    for i, opt in enumerate(options, start=1):
        print(f"  {i}. {opt}")
    raw = input(f"Enter a number [1-{len(options)}], or press Enter for 1: ").strip()
    if not raw:
        return options[0]
    try:
        idx = int(raw) - 1
        if 0 <= idx < len(options):
            return options[idx]
    except ValueError:
        pass
    print(f"Didn't recognize '{raw}' -- using option 1.")
    return options[0]


_ALL_LABELS = "ALL -- every label found"


def _run_interactive() -> None:
    labels = discover_labels()
    if not labels:
        raise SystemExit(
            "No comparable output found for the active strategy. Run the same backtest CLI once with "
            "enable_iceberg=false and once with it true first (strategies/<name>/config.json), for at "
            "least one symbol or MULTI_BACKTEST."
        )

    print("Found normal + iceberg output pairs for:")
    choice = _prompt_choice("Which one do you want to compare?", [_ALL_LABELS] + labels)
    if choice == _ALL_LABELS:
        print(f"\nRunning the comparison for {len(labels)} label(s): {', '.join(labels)}\n")
        for label in labels:
            _run(label)
        return
    _run(choice)


def _run(label: str) -> None:
    try:
        compare(label)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Skipped {label}: {exc}")


def main() -> None:
    if len(sys.argv) < 2:
        _run_interactive()
        return
    _run(sys.argv[1])


if __name__ == "__main__":
    main()
