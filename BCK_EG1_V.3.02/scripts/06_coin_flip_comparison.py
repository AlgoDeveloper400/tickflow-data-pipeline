"""Is the active strategy actually better than a 50/50 coin flip?

Reads a REAL run's output tree and its coin_flip_baseline sibling tree (see
config.json's coin_flip_baseline block) and produces overlay/comparison
charts. Both trees must already exist -- run the same backtest CLI once with
coin_flip_baseline.enabled=false, once with it true, THEN run this.

Run it with no arguments for an interactive menu (pick the label and mode
from what's actually on disk):
    python scripts/06_coin_flip_comparison.py

Or pass them directly for scripting:
    python scripts/06_coin_flip_comparison.py <LABEL> [--mode standard|rolling|monte_carlo|all]

LABEL is a symbol (e.g. XAUUSD) for a single-symbol run, "MULTI_BACKTEST" for
a standard portfolio run, or "MULTI_ROLLING_VALIDATION" for a rolling-
validation portfolio run. --mode defaults to "all" (every applicable
comparison for that label). "monte_carlo" reuses the existing bootstrap
Monte Carlo machinery against both standard and rolling data if both exist.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.reporting.winlong  # noqa: F401 -- patches savefig/to_csv for Windows long paths on import
from core.comparison.coin_flip_comparison import (
    compare_standard, compare_rolling, compare_monte_carlo, discover_labels,
)

_MODE_CHOICES = ["standard", "rolling", "monte_carlo", "all"]


def _prompt_choice(prompt: str, options: list[str], default_index: int = 0) -> str:
    print(f"\n{prompt}")
    for i, opt in enumerate(options, start=1):
        marker = " (default)" if i - 1 == default_index else ""
        print(f"  {i}. {opt}{marker}")
    raw = input(f"Enter a number [1-{len(options)}], or press Enter for the default: ").strip()
    if not raw:
        return options[default_index]
    try:
        idx = int(raw) - 1
        if 0 <= idx < len(options):
            return options[idx]
    except ValueError:
        pass
    print(f"Didn't recognize '{raw}' -- using the default.")
    return options[default_index]


_ALL_LABELS = "ALL -- every label found, every mode"


def _run_interactive() -> None:
    found = discover_labels()
    all_labels = sorted(set(found["standard"]) | set(found["rolling"]))
    if not all_labels:
        raise SystemExit(
            "No comparable output found for the active strategy. Run the same backtest CLI once with "
            "coin_flip_baseline.enabled=false and once with it true first (see config.json's "
            "coin_flip_baseline block), for at least one symbol or MULTI_BACKTEST/MULTI_ROLLING_VALIDATION."
        )

    print("Found real + coin-flip output pairs for:")
    choice = _prompt_choice("Which one do you want to compare?", [_ALL_LABELS] + all_labels)
    if choice == _ALL_LABELS:
        print(f"\nRunning every comparison (all modes) for {len(all_labels)} label(s): {', '.join(all_labels)}\n")
        for label in all_labels:
            _run(label, "all")
        return

    mode = _prompt_choice("Which comparison?", _MODE_CHOICES, default_index=len(_MODE_CHOICES) - 1)
    _run(choice, mode)


def _run(label: str, mode: str) -> None:
    ran_any = False
    if mode in ("standard", "all"):
        try:
            compare_standard(label)
            ran_any = True
        except FileNotFoundError as exc:
            print(f"Skipped standard comparison: {exc}")
    if mode in ("rolling", "all"):
        try:
            compare_rolling(label)
            ran_any = True
        except FileNotFoundError as exc:
            print(f"Skipped rolling comparison: {exc}")
    if mode in ("monte_carlo", "all"):
        for mc_mode in ("standard", "rolling"):
            try:
                compare_monte_carlo(label, mode=mc_mode)
                ran_any = True
            except FileNotFoundError as exc:
                print(f"Skipped Monte Carlo ({mc_mode}) comparison: {exc}")

    if not ran_any:
        raise SystemExit(
            f"No comparable output found for label '{label}'. Run the same backtest CLI once with "
            f"coin_flip_baseline.enabled=false and once with it true first."
        )


def main() -> None:
    if len(sys.argv) < 2:
        _run_interactive()
        return

    label = sys.argv[1]
    mode = "all"
    if "--mode" in sys.argv:
        mode = sys.argv[sys.argv.index("--mode") + 1]
    _run(label, mode)


if __name__ == "__main__":
    main()
