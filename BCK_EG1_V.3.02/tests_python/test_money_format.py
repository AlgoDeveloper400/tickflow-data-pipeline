"""Checks for core/reporting/money_format.py -- the K / M / B formatting every
chart and console line uses. Expected strings are written out by hand.

    python tests_python/test_money_format.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.reporting.money_format import abbrev_money, full_money, label_is_money


def main() -> int:
    failures = 0
    checks = 0

    def eq(got, want, what):
        nonlocal failures, checks
        checks += 1
        if got != want:
            failures += 1
            print(f"  FAIL: {what} -- got {got!r}, expected {want!r}")

    # --- the exact number that prompted this: it must never come out as 1.09557e+06 ---
    eq(abbrev_money(1_095_570.0), "$1.10M", "the reported 1.09557e+06 balance")
    eq(full_money(1_095_570.123), "$1,095,570.12", "same balance, full comma form")

    # --- each unit boundary ---
    eq(abbrev_money(950), "$950", "below 1K stays a plain whole number")
    eq(abbrev_money(950.5), "$950.50", "below 1K keeps real cents")
    eq(abbrev_money(1_000), "$1.00K", "exactly 1K")
    eq(abbrev_money(12_500), "$12.50K", "12.5K, fixed 2 decimals")
    eq(abbrev_money(214_350), "$214.35K", "214.35K")
    eq(abbrev_money(1_000_000), "$1.00M", "exactly 1M")
    eq(abbrev_money(2_350_000_000), "$2.35B", "billions")
    eq(abbrev_money(4_200_000_000_000), "$4.20T", "trillions, for completeness")

    # --- axis style: trailing zeros stripped so a tick column reads cleanly ---
    eq(abbrev_money(500_000, strip_zeros=True), "$500K", "axis tick 500K")
    eq(abbrev_money(1_000_000, strip_zeros=True), "$1M", "axis tick 1M")
    eq(abbrev_money(1_500_000, strip_zeros=True), "$1.5M", "axis tick 1.5M")
    eq(abbrev_money(200_000, strip_zeros=True), "$200K", "account size label 200K")
    eq(abbrev_money(0, strip_zeros=True), "$0", "zero")

    # --- rounding overflow must roll UP a unit, never print "$1000.00K" ---
    eq(abbrev_money(999_999.5), "$1.00M", "999,999.5 rolls up to 1.00M, not 1000.00K")
    eq(abbrev_money(999_999_999), "$1.00B", "999,999,999 rolls up to 1.00B, not 1000.00M")
    eq(abbrev_money(999.999), "$1.00K", "999.999 rolls up to 1.00K")

    # --- negatives keep the sign in front of the symbol ---
    eq(abbrev_money(-1_095_570), "-$1.10M", "negative millions")
    eq(abbrev_money(-40_000, strip_zeros=True), "-$40K", "negative thousands, axis style")
    eq(full_money(-1_234.5), "-$1,234.50", "negative full form")

    # --- non-finite values never crash a chart ---
    eq(abbrev_money(float("nan")), "n/a", "NaN")
    eq(abbrev_money(float("inf")), "$inf", "+inf")
    eq(abbrev_money(float("-inf")), "-$inf", "-inf")

    # --- which axis labels count as money (this drives the automatic axis formatting) ---
    for label in ("Capital ($)", "Net PnL ($)", "Total payout received ($)", "Account balance ($)",
                  "USD lost, peak to trough", "Cumulative PnL ($)", "$", "Avg PnL ($)"):
        eq(label_is_money(label), True, f"'{label}' is a money axis")
    # The real false positive that shipped briefly: this FTMO fan-chart x-axis (trading days!) contains
    # the word "payout" and must NOT be treated as dollars.
    for label in ("Trading day (payout swept every 21 days -- the sawtooth drops)", "Account balance growth (%)",
                  "Capital utilisation (%)", "Trade #", "Win rate (%)", "How often", "Months elapsed",
                  "Consecutive losing trades", "Hours in trade", "Drawdown from peak (%)", ""):
        eq(label_is_money(label), False, f"'{label}' is NOT a money axis")

    if failures:
        print(f"money_format: {failures} of {checks} check(s) FAILED.")
        return 1
    print(f"money_format: {checks} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
