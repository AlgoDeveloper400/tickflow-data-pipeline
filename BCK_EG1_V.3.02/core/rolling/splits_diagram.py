"""Generate rolling_validation_splits.png — signal-count window logic."""

from __future__ import annotations

import json
from pathlib import Path

from core.reporting import mpl_setup  # noqa: F401  (sets Agg + fast PNG before pyplot)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

from core.rolling.window_planning import (
    _plan_window_chunks,
    _resolve_window_ratios,
    _split_window,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "rolling_validation_splits.png"

EXAMPLE_TOTAL = 668


def _load_validation_params() -> dict:
    cfg_path = ROOT / "config.json"
    with cfg_path.open(encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg.get("validation", {})


def _lane_height(total: int) -> float:
    """Y scale so block width/height look balanced (not squashed)."""
    return max(18.0, total / 14.0)


def _draw_block(ax, x, width, y, height, color, label, text_color="white", fontsize=9):
    rect = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.015,rounding_size=0.35",
        facecolor=color,
        edgecolor="white",
        linewidth=1.4,
    )
    ax.add_patch(rect)
    if label and width >= 8:
        ax.text(
            x + width / 2,
            y + height / 2,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=text_color,
            fontweight="bold",
            linespacing=1.25,
        )


def _setup_lane_ax(ax, x_max: float, lane_h: float, *, top_pad: float = 6.0):
    ax.set_xlim(-x_max * 0.04, x_max * 1.02)
    ax.set_ylim(-2.5, lane_h + top_pad)
    ax.axis("off")
    ax.set_aspect("equal", adjustable="box")


def generate_splits_diagram(
    total_signals: int = EXAMPLE_TOTAL,
    output_path: Path = OUTPUT,
) -> Path:
    params = _load_validation_params()
    bt_r, wf_r = _resolve_window_ratios(params)
    target = params.get("target_windows")
    try:
        target_n = int(target) if target is not None else None
        if target_n is not None and target_n < 1:
            target_n = None
    except (TypeError, ValueError):
        target_n = None
    chunks = _plan_window_chunks(total_signals, target_windows=target_n)

    bt_pct = int(round(bt_r * 100))
    wf_pct = int(round(wf_r * 100))
    lane_h = _lane_height(total_signals)
    n_windows = len(chunks)

    fig = plt.figure(figsize=(16, 13))
    fig.patch.set_facecolor("#fafafa")

    fig.text(
        0.5,
        0.97,
        "Rolling Validation — Paired Signal-Count Windows",
        ha="center",
        va="top",
        fontsize=18,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.935,
        f"Example: {total_signals} entry signals  ·  {n_windows} paired windows  ·  "
        f"backtest_ratio {bt_pct}% IS + walk_forward_ratio {wf_pct}% OOS within each chunk",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#444",
    )

    ax1 = fig.add_axes([0.07, 0.58, 0.86, 0.22])
    _setup_lane_ax(ax1, total_signals, lane_h, top_pad=8.0)

    ax1.text(0, lane_h + 7.2, "Phase 1 — Rolling backtest", fontsize=13, fontweight="bold", va="bottom")
    ax1.text(
        0,
        lane_h + 4.8,
        "One window per chunk — 100% of chunk (ratios do NOT apply here)",
        fontsize=10,
        color="#555",
        va="bottom",
    )

    y, h = lane_h * 0.25, lane_h * 0.55
    x = 0.0
    for i, size in enumerate(chunks):
        _draw_block(ax1, x, size, y, h, "#2980b9", f"W{i:03d}\n{size} sig", fontsize=9)
        x += size

    ax1.annotate(
        "",
        xy=(total_signals, y - 1.2),
        xytext=(0, y - 1.2),
        arrowprops=dict(arrowstyle="<->", color="#666", lw=1.2),
    )
    ax1.text(total_signals / 2, y - 2.0, "signal index →", ha="center", fontsize=9, color="#666")

    ax2 = fig.add_axes([0.07, 0.14, 0.86, 0.34])
    _setup_lane_ax(ax2, total_signals, lane_h, top_pad=10.0)

    ax2.text(0, lane_h + 9.5, "Phase 2 — Walk-forward (paired)", fontsize=13, fontweight="bold", va="bottom")
    ax2.text(
        0,
        lane_h + 6.8,
        f"Same {n_windows} chunks as Phase 1 — each split {bt_pct}% IS + {wf_pct}% OOS (no sliding overlap)",
        fontsize=10,
        color="#555",
        va="bottom",
    )

    y_is, y_oos = lane_h * 0.58, lane_h * 0.08
    h_bar = lane_h * 0.38
    label_x = -total_signals * 0.035
    ax2.text(label_x, y_is + h_bar / 2, "IS", fontsize=10, fontweight="bold", va="center", ha="right")
    ax2.text(label_x, y_oos + h_bar / 2, "OOS", fontsize=10, fontweight="bold", va="center", ha="right")

    x = 0.0
    for i, size in enumerate(chunks):
        train, test = _split_window(size, bt_r, wf_r)
        _draw_block(ax2, x, train, y_is, h_bar, "#27ae60", f"W{i:03d}\n{train} sig", fontsize=8)
        _draw_block(ax2, x + train, test, y_oos, h_bar, "#e67e22", f"{test} sig", fontsize=8)
        if i == 0:
            ax2.axvline(x + train, ymin=0.05, ymax=0.95, color="#999", linestyle="--", linewidth=1.2)
            ax2.text(
                x + train,
                y_oos - 1.0,
                "IS → OOS\n(within chunk)",
                ha="center",
                fontsize=8.5,
                color="#666",
            )
        ax2.plot([x, x], [y_oos - 0.5, y_is + h_bar + 0.3], color="#2980b9", lw=0.8, alpha=0.35)
        x += size

    ax2.text(
        total_signals * 0.55,
        lane_h * 0.35,
        f"W000 backtest (Phase 1) and W000 walk-forward (Phase 2)\n"
        f"cover the same signal dates — one pair per chunk.",
        fontsize=9,
        color="#444",
        va="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#fff9e6", edgecolor="#e6d48a"),
    )

    ax2.annotate(
        "",
        xy=(total_signals, y_oos - 1.2),
        xytext=(0, y_oos - 1.2),
        arrowprops=dict(arrowstyle="<->", color="#666", lw=1.2),
    )
    ax2.text(total_signals / 2, y_oos - 2.0, "signal index →", ha="center", fontsize=9, color="#666")
    ax2.text(
        total_signals / 2,
        -1.5,
        f"{n_windows} windows  ·  sizes: {', '.join(str(c) for c in chunks)}  ·  paired 1:1 with Phase 1",
        ha="center",
        fontsize=9.5,
        color="#333",
    )

    patches = [
        mpatches.Patch(color="#2980b9", label="backtest window (Phase 1)"),
        mpatches.Patch(color="#27ae60", label=f"IS train ({bt_pct}%)"),
        mpatches.Patch(color="#e67e22", label=f"OOS test ({wf_pct}%)"),
    ]
    fig.legend(
        handles=patches,
        loc="lower center",
        ncol=3,
        fontsize=10,
        frameon=True,
        bbox_to_anchor=(0.5, 0.02),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    return output_path


if __name__ == "__main__":
    path = generate_splits_diagram()
    print(f"Saved: {path}")
