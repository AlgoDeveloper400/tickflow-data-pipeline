"""Signal-count window planning arithmetic, for the splits diagram only.

IMPORTANT: core/rolling/rolling_windows.cpp is the source of truth for window
planning — it is what every actual backtest uses, and the regression suite
covers it ("rolling window planning regression check"). The three pure
functions below are a Python mirror of that logic, copied unchanged from the
Python engine's core/rolling/rolling_windows.py that the C++
was ported from.

They exist for one reason: core/rolling/generate_splits_diagram.py draws an
illustration of how a signal count is chunked and split, and that diagram is a
standalone explainer (it is NOT part of any pipeline and never touches a real
run's output). Nothing else may import this module — if you need real window
boundaries, read summary_by_window.csv from a rolling run instead, which comes
straight from the C++ planner.
"""

from __future__ import annotations


def resolve_window_ratios(params: dict) -> tuple[float, float]:
    """backtest_ratio + walk_forward_ratio = 100% of each walk-forward window."""
    bt = float(params.get("backtest_ratio", 0.75))
    wf = float(params.get("walk_forward_ratio", 0.25))
    total = bt + wf
    if total <= 0:
        return 0.75, 0.25
    return bt / total, wf / total


def split_window(window_size: int, backtest_ratio: float, walk_forward_ratio: float) -> tuple[int, int]:
    """Split one window (100%) into IS + OOS signal counts."""
    train = max(3, int(round(window_size * backtest_ratio)))
    train = min(train, window_size - 2)
    test = window_size - train
    return train, max(2, test)


def plan_window_chunks(total: int, *, target_windows: int | None = None) -> list[int]:
    """
    Split total entry signals into ~equal chunks (~100 signals each).
    When total doesn't divide evenly, +1 signal is distributed across the first windows
    (e.g. 668 -> [96,96,96,95,95,95,95] — not a fixed size for every window).
    """
    if total <= 12:
        return [total]
    if target_windows is not None and target_windows >= 1:
        n_windows = min(target_windows, total // 3)
        n_windows = max(1, n_windows)
    else:
        n_windows = max(3, round(total / 100))
        n_windows = min(n_windows, total // 3)
    base, rem = divmod(total, n_windows)
    return [base + 1] * rem + [base] * (n_windows - rem)


# Aliases matching the Python engine's private names, so splits_diagram.py can
# be used unmodified from the Python engine.
_resolve_window_ratios = resolve_window_ratios
_split_window = split_window
_plan_window_chunks = plan_window_chunks
