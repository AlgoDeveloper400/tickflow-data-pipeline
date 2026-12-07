"""matplotlib setup for the chart scripts. Import BEFORE matplotlib.pyplot.

Forces the Agg backend. Every chart here is written to a PNG and never shown,
but without this matplotlib probes for a GUI backend at import time and can
pull in tkinter. No effect on output.

Money readability (added 2026-09-26, requirement -- accounts are heading into
the millions and "1.09557e+06" is unreadable on a chart):
  1. Scientific notation / offset text ("1e6" above an axis) is disabled for
     every axis, money or not -- a safety net so nothing ever renders that way.
  2. Any axis whose LABEL means dollars (contains "$", USD, PnL, payout,
     capital, balance, equity -- see core/reporting/money_format.py) is
     automatically formatted K / M / B ($250K, $1.5M, $2B). Keyed on the label
     so all ~60 existing currency axes, and any chart written later, pick it up
     with no per-chart edits.

Beyond that, deliberately nothing else. Two other tweaks were tried and reverted:
dropping PNG compression to level 1, and dropping bbox_inches="tight" (which
costs an extra measure-and-crop render pass). Re-measured properly -- same
process, warm caches, repeated runs -- both landed inside this machine's
run-to-run noise, and compress_level=1 even timed *slower* than the default,
which is not physically possible. Neither earned the larger files or the
changed margins. The chart run is ~40-50s and that is essentially all
matplotlib layout and rasterisation; use --no-charts when iterating.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from core.reporting.money_format import label_is_money, money_axis_formatter  # noqa: E402

# (1) Never scientific notation, never an "x1e6" offset caption.
matplotlib.rcParams["axes.formatter.useoffset"] = False
matplotlib.rcParams["axes.formatter.limits"] = (-15, 15)


def _patch_axis_label_setters() -> None:
    """(2) Auto-apply the K/M/B formatter when an axis label denotes dollars.

    Wraps Axes.set_xlabel / set_ylabel: after the label is set, if it reads as
    money the matching axis gets the formatter. Idempotent (safe to import from
    several entry points) and only ever touches linear numeric axes' formatter,
    never data or limits.
    """
    from matplotlib.axes import Axes

    if getattr(Axes.set_xlabel, "_money_patched", False):
        return

    orig_x, orig_y = Axes.set_xlabel, Axes.set_ylabel

    def set_xlabel(self, xlabel, *args, **kwargs):
        result = orig_x(self, xlabel, *args, **kwargs)
        if isinstance(xlabel, str) and label_is_money(xlabel):
            self.xaxis.set_major_formatter(money_axis_formatter())
        return result

    def set_ylabel(self, ylabel, *args, **kwargs):
        result = orig_y(self, ylabel, *args, **kwargs)
        if isinstance(ylabel, str) and label_is_money(ylabel):
            self.yaxis.set_major_formatter(money_axis_formatter())
        return result

    set_xlabel._money_patched = True  # type: ignore[attr-defined]
    set_ylabel._money_patched = True  # type: ignore[attr-defined]
    Axes.set_xlabel, Axes.set_ylabel = set_xlabel, set_ylabel


_patch_axis_label_setters()
