"""Rolling-validation combined/ outputs: stitched CSVs + charts.

Python's save_phase_main_outputs() -> save_main_style_outputs(): take the
stitched all_windows.csv the C++ engine wrote for a phase, derive that phase's
trades.csv/summary.csv from it, and draw the charts. Unlike the standard
pipeline's flat layout, everything here is split csv/ + charts/.

Lives in a module rather than in scripts/ so both generate_charts.py (one
directory at a time) and generate_rolling_reports.py (a whole run in one
process) can call it without paying a second interpreter start-up.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from core.metrics.rolling_metrics import engine_trades, metrics_from_trades
from core.reporting.winlong import winlong
from core.reporting.plotting import plot_equity_curve
from core.reporting.trade_analysis import plot_symbol_breakdown, plot_trade_analysis
from core.reporting.drawdown_recovery import plot_drawdown_recovery
from core.reporting.trade_swing import plot_trade_swing
from core.reporting.monthly_recovery import plot_monthly_and_recovery
from core.reporting.regime_analysis import plot_regime_analysis
from core.reporting.parallel_charts import run_plans
from core.reporting.standard_charts import standard_plans


def _move_pngs_to_charts(source_dir: Path, target_charts: Path) -> None:
    """Python's move_pngs_to_charts(): plot_* write PNGs beside their CSVs.
    Uses winlong() because shutil.move's CopyFile2 call is stricter about
    Windows' 260-char MAX_PATH than the plain writes that got these PNGs
    here in the first place (see core/reporting/winlong.py)."""
    target_charts.mkdir(parents=True, exist_ok=True)
    for png in source_dir.glob("*.png"):
        dest = target_charts / png.name
        if dest.exists():
            dest.unlink()
        shutil.move(winlong(png), winlong(dest))


def write_combined_outputs(base_dir: Path, label: str, out_of_sample: bool) -> bool:
    """Build one combined/ directory's CSVs and charts. False if there's nothing there."""
    out_csv = base_dir / "csv"
    stitched = out_csv / "all_windows.csv"
    if not stitched.exists():
        print(f"No stitched trades at {stitched} -- nothing to plot.")
        return False

    tagged_df = pd.read_csv(stitched, parse_dates=["date"])
    if tagged_df.empty:
        print(f"{stitched} has no rows -- nothing to plot.")
        return False

    df = engine_trades(tagged_df)
    out_csv.mkdir(parents=True, exist_ok=True)
    trades_name = "trades_out_of_sample.csv" if out_of_sample else "trades.csv"
    summary_name = "summary_out_of_sample.csv" if out_of_sample else "summary.csv"
    df.to_csv(out_csv / trades_name, index=False)
    pd.DataFrame([metrics_from_trades(df)]).to_csv(out_csv / summary_name, index=False)

    title_suffix = "Out-of-Sample" if out_of_sample else ""
    out_charts = base_dir / "charts"
    out_charts.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(df)} trades from {stitched}")
    # Same chart set as every standard folder, drawn on several cores (see parallel_charts.py); the equity curve
    # goes straight to charts/, everything else is drawn into csv/ and moved afterwards.
    run_plans(standard_plans(df, label, out_csv, title_suffix, equity_dir=out_charts))
    _move_pngs_to_charts(out_csv, out_charts)

    print(f"Charts saved to {out_charts}")
    return True
