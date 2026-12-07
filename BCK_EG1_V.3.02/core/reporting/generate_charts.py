"""
Draws the backtest charts from a C++-engine trades.csv.

This is the Python half of the split described in Python To C++ Migration.txt:
the C++ engine (10_single_symbol_backtest_cli.exe / 03_multi_backtest_cli.exe) runs the
actual backtest and writes trades.csv/summary.csv (or, for the walk-forward
out-of-sample phase, trades_out_of_sample.csv/summary_out_of_sample.csv);
this script reads that CSV and produces the same charts the old Python
engine's core/reporting module drew (core/reporting/plotting.py,
trade_analysis.py, drawdown_recovery.py -- copied there unmodified, since
plotting stays Python per the migration spec). No backtest logic lives here
-- this file itself is just the runnable entry point; the actual plotting
code lives under core/reporting and core/analysis, same layout the C++ side
uses (mirrors the Python engine's own structure, per the migration spec).

Usage:
    python core/reporting/generate_charts.py <LABEL> [PHASE]
    python core/reporting/generate_charts.py --combined <BASE_DIR> <LABEL> [--out-of-sample]

LABEL is a symbol (e.g. XAUUSD) for a single-symbol run, or MULTI_BACKTEST
for a portfolio run. PHASE is one of backtest / in_sample / out_of_sample,
matching the C++ CLI's output subfolder (walk_forward.enabled in config.json
controls whether "backtest" or "in_sample"+"out_of_sample" get written).
PHASE is optional -- if omitted, this script looks for backtest/ first, then
in_sample/, and tells you what's actually there if neither exists.

Looks for the CSV at {output_root}/{strategy_name}/standard/{LABEL}/{PHASE}/trades[_out_of_sample].csv
-- the same path the C++ CLI writes it to -- and saves every chart into that
same folder. Works unchanged for a portfolio trades.csv: plot_symbol_breakdown()
only does anything when the "symbol" column has more than one distinct value,
which is exactly the single-symbol-vs-portfolio distinction.

--combined is the rolling-validation form, and is NOT flat: BASE_DIR is a
rolling phase's combined/ directory, whose stitched csv/all_windows.csv the C++
engine already wrote. It reproduces Python's save_phase_main_outputs() ->
save_main_style_outputs() exactly: derive csv/trades.csv (tag columns dropped)
and csv/summary.csv from the stitched file, draw the charts, and leave every
PNG in charts/ with the analysis CSVs in csv/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == "__main__":
    # Start the chart workers NOW: they import numpy/pandas/matplotlib in parallel with this process doing the
    # same below, instead of after it (see core/reporting/parallel_charts.py). Not done when imported (tests,
    # chart_audit) -- only a real chart run is going to draw.
    from core.reporting.parallel_charts import warm_up
    warm_up()

import pandas as pd

import core.reporting.winlong  # noqa: F401 -- patches savefig/to_csv for Windows long paths on import
from core.config.config_loader import get_strategy_output_root
from core.reporting.plotting import plot_equity_curve
from core.reporting.trade_analysis import plot_symbol_breakdown, plot_trade_analysis
from core.reporting.drawdown_recovery import plot_drawdown_recovery
from core.reporting.trade_swing import plot_trade_swing
from core.reporting.monthly_recovery import plot_monthly_and_recovery
from core.reporting.regime_analysis import plot_regime_analysis
from core.reporting.parallel_charts import run_plans
from core.reporting.standard_charts import standard_plans


def _output_root() -> Path:
    return get_strategy_output_root()


def _resolve_phase(root: Path, phase: str | None) -> str:
    if phase is not None:
        return phase
    for candidate in ("backtest", "in_sample"):
        if (root / candidate / "trades.csv").exists():
            return candidate
    raise SystemExit(
        f"No trades.csv found under {root}/backtest or {root}/in_sample -- "
        "run 10_single_symbol_backtest_cli.exe / 03_multi_backtest_cli.exe first, or pass a PHASE explicitly."
    )


def draw_standard_charts(trades_df: pd.DataFrame, label: str, out_dir: Path, title_suffix: str = "") -> None:
    """Every chart one standard-tree phase folder gets. Shared by main() below and by
    core/reporting/chart_audit.py, so a chart added here can never be missing from one of them."""
    # The charts are independent, so they are drawn on several CPU cores (same files, same console output --
    # see parallel_charts.py; BCK_CHART_WORKERS=1 draws them one at a time).
    run_plans(standard_plans(trades_df, label, out_dir, title_suffix))


def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "--combined":
        if len(sys.argv) < 4:
            raise SystemExit(
                "Usage: python core/reporting/generate_charts.py --combined <BASE_DIR> <LABEL> [--out-of-sample]"
            )
        from core.reporting.combined_outputs import write_combined_outputs

        write_combined_outputs(
            Path(sys.argv[2]),
            sys.argv[3],
            out_of_sample="--out-of-sample" in sys.argv[4:],
        )
        return

    # Optional "--tree NAME": which output sub-folder the run wrote to ("standard" by default;
    # "standard_coin_flip" / "standard_iceberg" for those modes). Pulled out first so the
    # positional arguments below stay exactly as before.
    args = sys.argv[1:]
    tree = "standard"
    if "--tree" in args:
        i = args.index("--tree")
        if i + 1 >= len(args):
            raise SystemExit("--tree needs a folder name, e.g. --tree standard_iceberg")
        tree = args[i + 1]
        del args[i:i + 2]
        if not tree.startswith("standard") or not tree.replace("_", "").isalnum():
            raise SystemExit(f"--tree must be a standard* folder name, got {tree!r}")

    if len(args) < 1:
        raise SystemExit("Usage: python core/reporting/generate_charts.py <LABEL> [backtest|in_sample|out_of_sample] "
                         "[--tree standard_coin_flip|standard_iceberg]")
    label = args[0]
    phase_arg = args[1] if len(args) > 1 else None

    root = _output_root() / tree / label
    phase = _resolve_phase(root, phase_arg)
    out_dir = root / phase

    if phase == "out_of_sample":
        trades_path = out_dir / "trades_out_of_sample.csv"
        title_suffix = "Out-of-Sample"
    else:
        trades_path = out_dir / "trades.csv"
        title_suffix = ""

    if not trades_path.exists():
        raise SystemExit(f"No trades CSV found at {trades_path}.")

    trades_df = pd.read_csv(trades_path, parse_dates=["date"])
    if trades_df.empty:
        print(f"{trades_path} has no rows -- nothing to plot.")
        return

    print(f"Loaded {len(trades_df)} trades from {trades_path}")
    draw_standard_charts(trades_df, label, out_dir, title_suffix)

    print(f"\nAll charts saved to {out_dir}")


if __name__ == "__main__":
    main()
