"""
Draws the charts for core::sizing's breakeven/trailing-stop sweep.

Same "C++ runs it, Python draws it" split as generate_sizing_charts.py --
core::sizing::run_breakeven_trailing_sweep() runs the grid of backtests and
writes csv/sweep_results.csv; this script reads that CSV and draws:

    margin_call_heatmap.png          -- breakeven_multiplier x trailing_multiplier,
                                         colored by margin calls + insufficient-margin
                                         events (same safety signal as the stoploss/
                                         lot sweep -- see core/sizing/sizing_sweep.h)
    max_drawdown_heatmap.png         -- same grid, peak-to-trough drawdown %
    cost_pct_heatmap.png             -- same grid, commission+slippage as % of the
                                         FIXED dollar risk (breakeven/trailing change
                                         WHEN a trade exits, which changes average
                                         cost per trade even though lot_size doesn't move)
    take_profit_hit_rate_heatmap.png -- same grid, % of filled trades that hit TP

stoploss_points, lot_size, and therefore dollar_risk_per_trade /
dollar_reward_per_trade are FIXED for every cell in this sweep (see
breakeven_trailing_sweep.h) -- a heatmap of a constant would just be one flat
color, the exact complaint that got the original stoploss/lot sweep's
safe_frontier.png chart replaced. Those fixed numbers are shown once, as a
caption on every chart, instead.

The actual drawing logic lives in core/reporting/sweep_heatmap.py (shared with
generate_sizing_charts.py) -- this file is just the runnable entry point: read
the CSV, decide what to plot, call the shared drawer.

Usage:
    python core/sizing/generate_breakeven_trailing_charts.py <BT_SWEEP_ROOT> <SYMBOL>

BT_SWEEP_ROOT is {output_root}/sizing_optimization/{SYMBOL}/breakeven_trailing
(core::sizing::breakeven_trailing_root()) -- reads BT_SWEEP_ROOT/csv/sweep_results.csv,
writes into BT_SWEEP_ROOT/charts/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import core.reporting.winlong  # noqa: F401 -- patches savefig/to_csv for Windows long paths on import
from core.reporting.sweep_heatmap import draw_heatmap, pivot_grid

_AXIS_LABEL = lambda v: "Off" if v == 0 else f"{v:g}x"  # noqa: E731


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python core/sizing/generate_breakeven_trailing_charts.py <BT_SWEEP_ROOT> <SYMBOL>")
    root = Path(sys.argv[1])
    symbol = sys.argv[2]

    csv_path = root / "csv" / "sweep_results.csv"
    if not csv_path.exists():
        raise SystemExit(f"No sweep results at {csv_path} -- run the sizing sweep CLI first.")

    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"{csv_path} has no rows -- nothing to plot.")
        return

    print(f"Loaded {len(df)} grid cells from {csv_path}")

    charts_dir = root / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    def pivot(value_col: str) -> pd.DataFrame:
        return pivot_grid(df, "trailing_multiplier", "breakeven_multiplier", value_col)

    sweep_config_path = root / "sweep_config.json"
    stoploss_points = lot_size = dollar_risk = dollar_reward = None
    if sweep_config_path.exists():
        sc = json.loads(sweep_config_path.read_text(encoding="utf-8"))
        stoploss_points = sc.get("stoploss_points")
        lot_size = sc.get("lot_size")
        dollar_risk = sc.get("dollar_risk_per_trade")
    if dollar_risk is not None and not df.empty:
        dollar_reward = float(df["dollar_reward_per_trade"].iloc[0])
    caption = ""
    if stoploss_points is not None:
        # \$ escapes matplotlib's mathtext: a bare "$" toggles math mode, so
        # "$50 risk / $100" silently swallows both the signs AND the word
        # "risk" between them into italic math text instead of rendering it.
        caption = (f"Fixed for every cell: stoploss={stoploss_points:g} pts, lot={lot_size:g} "
                   rf"(\${dollar_risk:.0f} risk / \${dollar_reward:.0f} reward per trade)")

    df["unsafe_event_count"] = df["margin_call_count"] + df["insufficient_margin_count"]

    xlabel = "Breakeven Multiplier (x stoploss distance; 'Off' = enable_breakeven: false)"
    ylabel = "Trailing-Stop Multiplier (x stoploss distance; 'Off' = disabled)"
    zero_label = "Currently live (feature off)"

    draw_heatmap(
        pivot("unsafe_event_count"), f"{symbol}: Margin Safety (Breakeven x Trailing)",
        "Margin calls + insufficient-margin events (count)", charts_dir / "margin_call_heatmap.png",
        xlabel=xlabel, ylabel=ylabel, fmt="{:.0f}", axis_label_fn=_AXIS_LABEL,
        zero_cross_highlight=True, zero_cross_label=zero_label,
        subtitle="Lower = safer  |  0 = never blew the account", caption=caption)
    draw_heatmap(
        pivot("max_drawdown_pct") * 100.0, f"{symbol}: Max Drawdown (Breakeven x Trailing)",
        "Peak-to-trough drawdown (%)", charts_dir / "max_drawdown_heatmap.png",
        xlabel=xlabel, ylabel=ylabel, fmt="{:.0f}", axis_label_fn=_AXIS_LABEL,
        zero_cross_highlight=True, zero_cross_label=zero_label,
        subtitle="Lower = smoother equity curve", caption=caption)
    draw_heatmap(
        pivot("cost_pct_of_risk") * 100.0, f"{symbol}: Trading Cost Eaten Out of Your Risk (Breakeven x Trailing)",
        "Commission + slippage, as % of $ risked", charts_dir / "cost_pct_heatmap.png",
        xlabel=xlabel, ylabel=ylabel, fmt="{:.1f}%", axis_label_fn=_AXIS_LABEL,
        zero_cross_highlight=True, zero_cross_label=zero_label,
        subtitle="Lower = cheaper. Cost varies here because breakeven/trailing change WHEN a trade exits.",
        caption=caption)
    draw_heatmap(
        pivot("take_profit_hit_rate") * 100.0, f"{symbol}: Take-Profit Hit Rate (Breakeven x Trailing)",
        "% of filled trades that hit take-profit", charts_dir / "take_profit_hit_rate_heatmap.png",
        xlabel=xlabel, ylabel=ylabel, fmt="{:.0f}%", axis_label_fn=_AXIS_LABEL, higher_is_better=True,
        zero_cross_highlight=True, zero_cross_label=zero_label,
        subtitle="Higher = target reached more often", caption=caption)

    print(f"\nAll breakeven/trailing sweep charts saved to {charts_dir}")


if __name__ == "__main__":
    main()
