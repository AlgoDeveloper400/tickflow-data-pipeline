"""
Shared heatmap-drawing helper for core::sizing's grid-sweep charts.

Both sweeps (stoploss_points x lot_size in sizing_sweep.h, breakeven_multiplier
x trailing_multiplier in breakeven_trailing_sweep.h) draw the same shape of
chart from the same shape of CSV -- a 2D grid, colored by one metric, with an
optional highlighted region. This module holds that drawing logic once;
scripts/generate_sizing_charts.py and scripts/generate_breakeven_trailing_charts.py
are thin CLI entry points that call into it (see the "scripts/ holds only
runnable entry points, core/ holds the logic" project convention).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from core.reporting import mpl_setup  # noqa: F401  (sets Agg + fast PNG before pyplot)
import matplotlib.pyplot as plt


def pivot_grid(df: pd.DataFrame, index_col: str, columns_col: str, value_col: str) -> pd.DataFrame:
    """index_col as rows (descending, so 0/small values sit bottom-left --
    matches how someone reads a risk grid), columns_col as columns (ascending)."""
    pivot = df.pivot(index=index_col, columns=columns_col, values=value_col)
    return pivot.sort_index(ascending=False).sort_index(axis=1)


def draw_heatmap(
    pivot: pd.DataFrame,
    title: str,
    cbar_label: str,
    out_path: Path,
    *,
    xlabel: str,
    ylabel: str,
    fmt: str = "{:.0f}",
    subtitle: str = "",
    caption: str = "",
    higher_is_better: bool = False,
    axis_label_fn: Callable[[float], str] | None = None,
    cell_highlight: pd.DataFrame | None = None,
    cell_highlight_label: str = "",
    zero_cross_highlight: bool = False,
    zero_cross_label: str = "",
) -> None:
    """
    cell_highlight: a boolean pivot the SAME shape as `pivot` (build it with
        pivot_grid on a boolean column) -- draws a rectangle around every True
        cell. Used for sizing_sweep's target-$-risk band.
    zero_cross_highlight: outlines the whole row and column where the axis
        value is 0, instead of individual cells -- used for
        breakeven_trailing's "currently live (feature off)" marker, since
        that's a full row/column, not scattered cells.
    """
    fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(pivot.columns) + 2), max(6, 0.5 * len(pivot.index) + 2)))
    # Both quantities plotted here (unsafe-event counts, drawdown %) are
    # non-negative by construction. Anchoring vmin=0 avoids matplotlib's
    # symmetric-around-zero auto-scaling, which produces a nonsensical
    # negative colorbar range when every cell is 0 (e.g. an all-safe sweep).
    vmax = max(1.0, float(np.nanmax(pivot.values)) if not np.all(np.isnan(pivot.values)) else 1.0)
    # Red always means "bad", green always means "good", on every chart --
    # most of these metrics (margin calls, drawdown, cost%) are bad when HIGH,
    # so red=high (RdYlGn_r). take_profit_hit_rate is the opposite: a HIGH hit
    # rate is good, so it needs the colors reversed (plain RdYlGn) -- otherwise
    # the best cell on the chart would render red like a danger signal.
    cmap = "RdYlGn" if higher_is_better else "RdYlGn_r"
    im = ax.imshow(pivot.values, cmap=cmap, aspect="auto", vmin=0, vmax=vmax)

    labels_x = [axis_label_fn(v) for v in pivot.columns] if axis_label_fn else [f"{v:g}" for v in pivot.columns]
    labels_y = [axis_label_fn(v) for v in pivot.index] if axis_label_fn else [f"{v:g}" for v in pivot.index]
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(labels_x, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(labels_y)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    # Title + subtitle as two separate, smaller lines rather than one long
    # string -- a single long title overflowed past the figure edges and got
    # clipped (invisible on either side) instead of wrapping.
    ax.set_title(title, fontsize=12, fontweight="bold", pad=26)
    if subtitle:
        ax.text(0.5, 1.012, subtitle, transform=ax.transAxes, ha="center", va="bottom", fontsize=9, color="#444444")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=8)

    legend_added = False
    if cell_highlight is not None:
        for i in range(cell_highlight.shape[0]):
            for j in range(cell_highlight.shape[1]):
                if bool(cell_highlight.values[i, j]):
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="blue", linewidth=3))
        if cell_highlight.values.any():
            ax.add_patch(Rectangle((0, 0), 0, 0, fill=False, edgecolor="blue", linewidth=3, label=cell_highlight_label))
            legend_added = True

    if zero_cross_highlight:
        zero_col = list(pivot.columns).index(0.0) if 0.0 in pivot.columns else None
        zero_row = list(pivot.index).index(0.0) if 0.0 in pivot.index else None
        if zero_col is not None:
            ax.add_patch(Rectangle((zero_col - 0.5, -0.5), 1, pivot.shape[0], fill=False, edgecolor="blue",
                                    linewidth=2, linestyle="--"))
        if zero_row is not None:
            ax.add_patch(Rectangle((-0.5, zero_row - 0.5), pivot.shape[1], 1, fill=False, edgecolor="blue",
                                    linewidth=2, linestyle="--"))
        if zero_col is not None or zero_row is not None:
            ax.add_patch(Rectangle((0, 0), 0, 0, fill=False, edgecolor="blue", linewidth=2, linestyle="--",
                                    label=zero_cross_label))
            legend_added = True

    if legend_added:
        ax.legend(loc="upper left", bbox_to_anchor=(1.2, 1.0), fontsize=9, frameon=True)

    cbar = fig.colorbar(im, ax=ax, label=cbar_label)
    cbar.ax.yaxis.label.set_fontsize(11)
    if caption:
        fig.text(0.5, -0.02, caption, ha="center", va="top", fontsize=9, color="#444444")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved: {out_path}")
