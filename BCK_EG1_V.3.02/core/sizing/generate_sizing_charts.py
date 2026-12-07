"""
Draws the charts for core::sizing's stoploss/lot-size sweep.

This is the Python half of the same "C++ runs it, Python draws it" split
every other CLI in this engine uses (see core/reporting/trade_csv_writer.h) --
core::sizing::run_sizing_sweep() runs the actual grid of backtests and writes
csv/sweep_results.csv; this script reads that CSV and draws:

    margin_call_heatmap.png  -- stoploss_points x lot_size, colored by
                                 margin_call_count + insufficient_margin_count
                                 (i.e. every way that combination wasn't safe:
                                 either it opened and got force-closed by
                                 adverse price movement, or the requested lot
                                 was too big to even open against available
                                 margin in the first place -- see
                                 core/sizing/sizing_sweep.h's SizingGridCell.
                                 green = 0, i.e. safe; red = unsafe)
    max_drawdown_heatmap.png -- same grid, colored by peak-to-trough drawdown
                                 (context only -- this tool isn't a profit
                                 search, see sizing_sweep.h)
    dollar_risk_heatmap.png  -- same grid, colored by dollar_risk_per_trade
                                 (stoploss_points x lot_size x point_value --
                                 the actual $ lost if a single trade's stop is
                                 hit). Answers "what lot size goes with this
                                 stoploss" in the unit that matters: money, not
                                 an abstract lot number.
    cost_pct_heatmap.png     -- same grid, colored by cost_pct_of_risk (average
                                 commission + slippage per trade, as a % of
                                 dollar_risk_per_trade). Commission scales
                                 with lot_size and dollar risk scales with
                                 stoploss_points x lot_size, so lot_size
                                 cancels out of the commission share -- this
                                 chart shows empirically whether that holds,
                                 and whether slippage (which need not scale
                                 linearly, e.g. large-lot book-walk pricing)
                                 breaks the pattern.
    dollar_reward_heatmap.png -- same grid, colored by dollar_reward_per_trade
                                 (dollar_risk_per_trade x the hardcoded
                                 take_profit_multiplier from
                                 strategies/<strategy_name>/config.json
                                 -- NOT swept, see sizing_sweep.h). 0 everywhere
                                 if enable_take_profit is off.
    take_profit_hit_rate_heatmap.png -- same grid, colored by what fraction of
                                 FILLED trades actually exited via "Take
                                 profit" (measured from the same backtest
                                 already run for each cell, not derived) --
                                 answers "which stoploss/lot combos actually
                                 get there most often", not just which ones
                                 have the biggest target on paper.

The actual drawing logic lives in core/reporting/sweep_heatmap.py (shared with
generate_breakeven_trailing_charts.py) -- this file is just the runnable entry
point: read the CSV, decide what to plot, call the shared drawer.

Usage:
    python core/sizing/generate_sizing_charts.py <SIZING_ROOT> <SYMBOL>

SIZING_ROOT is {output_root}/sizing_optimization/{SYMBOL}/stoploss_lot (what
core::sizing::stoploss_lot_root() computes) -- reads SIZING_ROOT/csv/sweep_results.csv,
writes into SIZING_ROOT/charts/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import core.reporting.winlong  # noqa: F401 -- patches savefig/to_csv for Windows long paths on import
from core.reporting.sweep_heatmap import draw_heatmap, pivot_grid


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python core/sizing/generate_sizing_charts.py <SIZING_ROOT> <SYMBOL>")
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
        return pivot_grid(df, "lot_size", "stoploss_points", value_col)

    # sweep_config.json (written alongside csv/) carries the user's target
    # $ risk band -- see core::sizing::SizingSweepConfig::target_risk_min_usd/
    # target_risk_max_usd. Falls back to the struct's own defaults (35/50) if
    # the file predates this field.
    target_min, target_max = 35.0, 50.0
    sweep_config_path = root / "sweep_config.json"
    if sweep_config_path.exists():
        sweep_config = json.loads(sweep_config_path.read_text(encoding="utf-8"))
        target_min = sweep_config.get("target_risk_min_usd", target_min)
        target_max = sweep_config.get("target_risk_max_usd", target_max)

    df["unsafe_event_count"] = df["margin_call_count"] + df["insufficient_margin_count"]
    df["in_target_risk_band"] = df["dollar_risk_per_trade"].between(target_min, target_max)
    in_band = pivot_grid(df, "lot_size", "stoploss_points", "in_target_risk_band")
    band_label = f"Your target: ${target_min:g}-${target_max:g} risk/trade"
    in_band_count = int(df["in_target_risk_band"].sum())
    print(f"{in_band_count}/{len(df)} cells fall in the ${target_min:g}-${target_max:g} target risk band")

    xlabel = "Stoploss Distance (points)"
    ylabel = "Lot Size (lots)"

    draw_heatmap(
        pivot("unsafe_event_count"), f"{symbol}: Margin Safety",
        "Margin calls + insufficient-margin events (count)", charts_dir / "margin_call_heatmap.png",
        xlabel=xlabel, ylabel=ylabel, fmt="{:.0f}",
        cell_highlight=in_band, cell_highlight_label=band_label,
        subtitle="Lower = safer  |  0 = never blew the account")
    draw_heatmap(
        pivot("max_drawdown_pct") * 100.0, f"{symbol}: Max Drawdown",
        "Peak-to-trough drawdown (%)", charts_dir / "max_drawdown_heatmap.png",
        xlabel=xlabel, ylabel=ylabel, fmt="{:.0f}",
        cell_highlight=in_band, cell_highlight_label=band_label,
        subtitle="Lower = smoother equity curve")
    draw_heatmap(
        pivot("dollar_risk_per_trade"), f"{symbol}: Dollar Risk per Trade",
        "$ lost if stopped out", charts_dir / "dollar_risk_heatmap.png",
        xlabel=xlabel, ylabel=ylabel, fmt="${:.0f}",
        cell_highlight=in_band, cell_highlight_label=band_label,
        subtitle="What you lose if the stop is hit")
    draw_heatmap(
        pivot("cost_pct_of_risk") * 100.0, f"{symbol}: Trading Cost Eaten Out of Your Risk",
        "Commission + slippage, as % of $ risked", charts_dir / "cost_pct_heatmap.png",
        xlabel=xlabel, ylabel=ylabel, fmt="{:.1f}%",
        cell_highlight=in_band, cell_highlight_label=band_label,
        subtitle="Lower = cheaper  |  over 100% = costs exceed the stop itself")
    draw_heatmap(
        pivot("dollar_reward_per_trade"), f"{symbol}: Dollar Reward per Trade",
        "$ gained if take-profit is hit", charts_dir / "dollar_reward_heatmap.png",
        xlabel=xlabel, ylabel=ylabel, fmt="${:.0f}",
        cell_highlight=in_band, cell_highlight_label=band_label,
        subtitle="Take-profit target, from config's fixed multiplier")
    draw_heatmap(
        pivot("take_profit_hit_rate") * 100.0, f"{symbol}: Take-Profit Hit Rate",
        "% of filled trades that hit take-profit", charts_dir / "take_profit_hit_rate_heatmap.png",
        xlabel=xlabel, ylabel=ylabel, fmt="{:.0f}%", higher_is_better=True,
        cell_highlight=in_band, cell_highlight_label=band_label,
        subtitle="Higher = target reached more often")

    print(f"\nAll sizing sweep charts saved to {charts_dir}")


if __name__ == "__main__":
    main()
