"""Human-readable money formatting for every chart and label this engine draws.

Why this exists: matplotlib's default tick formatter (and Python/C++ default
float printing) switches to scientific notation once a value passes ~1e6, so a
$1,095,570 balance shows up as "1.09557e+06" -- unreadable on a chart, and this
engine is being used on accounts heading into the millions. This module gives
one consistent style everywhere:

    950            -> $950
    12_500         -> $12.5K
    214_350        -> $214.35K
    1_095_570      -> $1.10M
    2_350_000_000  -> $2.35B
    -1_095_570     -> -$1.10M

The C++ console output has an identical twin in core/platform/money_format.h so
the terminal and the charts read the same way.
"""

from __future__ import annotations

import re

_UNITS = ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K"))


def abbrev_money(value: float, decimals: int = 2, strip_zeros: bool = False, symbol: str = "$") -> str:
    """K / M / B (and T) abbreviation with the currency symbol.

    decimals: digits after the point on the abbreviated number (2 -> $1.10M).
    strip_zeros: drop trailing zeros ($1.10M -> $1.1M, $2.00M -> $2M) -- what
    axis ticks want, so a tick column reads $500K, $1M, $1.5M instead of a
    ragged mix of decimal places.
    """
    if value != value:  # NaN
        return "n/a"
    if value in (float("inf"), float("-inf")):
        return f"{'-' if value < 0 else ''}{symbol}inf"

    sign = "-" if value < 0 else ""
    mag = abs(value)

    def _fmt(scaled: float) -> str:
        text = f"{scaled:.{decimals}f}"
        if strip_zeros and "." in text:
            text = text.rstrip("0").rstrip(".")
        return text

    for i, (unit, suffix) in enumerate(_UNITS):
        if mag >= unit:
            text = _fmt(mag / unit)
            # 999,999.5 rounds to "1000.00K" -- roll UP into the next unit ("$1.00M") instead.
            if float(text) >= 1000 and i > 0:
                unit, suffix = _UNITS[i - 1]
                text = _fmt(mag / unit)
            return f"{sign}{symbol}{text}{suffix}"

    text = _fmt(mag) if mag != int(mag) else f"{int(mag)}"
    if float(text) >= 1000:  # e.g. 999.999 rounding up to 1000.00
        return f"{sign}{symbol}{_fmt(mag / 1e3)}K"
    return f"{sign}{symbol}{text}"


def full_money(value: float, decimals: int = 2, symbol: str = "$") -> str:
    """Plain comma-separated amount, never scientific notation: $1,095,570.12."""
    if value != value:
        return "n/a"
    sign = "-" if value < 0 else ""
    return f"{sign}{symbol}{abs(value):,.{decimals}f}"


def money_axis_formatter():
    """A matplotlib FuncFormatter that renders ticks as $250K / $1.5M / $2B."""
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda v, _pos: abbrev_money(v, decimals=2, strip_zeros=True))


# Axis labels that mean "this axis is dollars". Deliberately keyed on the label
# text so every chart -- including ones written later -- gets the readable
# formatter without anyone having to remember to ask for it. ONLY an explicit
# currency marker counts ("$" or the word USD): looser keywords (payout,
# balance, capital...) were tried first and wrongly turned the FTMO fan chart's
# "Trading day (payout swept every 21 days...)" x-axis into "$0, $50, $100".
_MONEY_LABEL = re.compile(r"\$|\bUSD\b")


def label_is_money(label: str) -> bool:
    return bool(label) and bool(_MONEY_LABEL.search(label))
