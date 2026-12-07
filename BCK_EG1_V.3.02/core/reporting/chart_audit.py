"""Chart audit: make sure every output folder that has trade data also has its charts.

Run automatically as the last step of the full pipeline (scripts 01 / 02), and runnable by hand:
    python core/reporting/chart_audit.py            # the active strategy under config.json's output_root
    python core/reporting/chart_audit.py <STRATEGY_FOLDER>

Looks at, under {output_root}/{strategy_name}/:
  standard*/<LABEL>/<phase>/            (standard, standard_coin_flip, standard_iceberg, both suffixes)
      needs trades.csv / trades_out_of_sample.csv  -> charts are PNGs beside it
  rolling_validation*/<LABEL>/.../combined/   (the csv/ + charts/ layout)
      needs csv/all_windows.csv                    -> charts are PNGs in charts/
A folder counts as complete when it has its trade-analysis dashboard PNG; anything with no PNGs at all,
or without that dashboard / the monthly-profit and recovery charts (a chart step that died half-way,
or results from before those charts existed), is redrawn with the same functions the
normal chart step uses. Folders that are complete are left untouched. Never raises: failures are listed
at the end so one bad folder can't stop the rest.

Rolling per-window folders (by_window/NNN/) hold only CSVs by design -- the rolling reports draw the
combined results and the cross-window overview -- so they are not audited.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.config.config_loader import get_strategy_output_root


# The drawing stack (pandas + matplotlib, about 10 s just to import on this machine) is loaded only when a folder
# really needs charts. The usual case at the end of a pipeline -- everything already drawn -- now costs a
# directory scan instead of a 10 s import. These are module attributes on purpose: the tests replace them.
def draw_standard_charts(*args, **kwargs):
    from core.reporting.generate_charts import draw_standard_charts as real  # imports winlong, pandas, matplotlib
    return real(*args, **kwargs)


def write_combined_outputs(*args, **kwargs):
    from core.reporting.combined_outputs import write_combined_outputs as real
    return real(*args, **kwargs)

DASHBOARD_GLOB = "*trade_analysis_dashboard.png"
# Charts added after the dashboard (monthly profit / drawdown recovery stats): a folder written
# before they existed is redrawn too, so older results pick them up on the next audit.
REQUIRED_GLOBS = (DASHBOARD_GLOB, "*monthly_profit.png", "*drawdown_recovery_stats.png",
                  "*regime_profitability.png", "*regime_drawdown_map.png")


def _is_complete(png_dir: Path) -> bool:
    return png_dir.is_dir() and all(any(png_dir.glob(g)) for g in REQUIRED_GLOBS)


def _audit_standard(strategy_root: Path, report: dict) -> None:
    for tree in sorted(p for p in strategy_root.glob("standard*") if p.is_dir()):
        for label_dir in sorted(p for p in tree.iterdir() if p.is_dir()):
            for phase in ("backtest", "in_sample", "out_of_sample"):
                phase_dir = label_dir / phase
                oos = phase == "out_of_sample"
                csv = phase_dir / ("trades_out_of_sample.csv" if oos else "trades.csv")
                if not csv.exists():
                    continue
                report["checked"] += 1
                if _is_complete(phase_dir):
                    continue
                where = f"{tree.name}/{label_dir.name}/{phase}"
                try:
                    import pandas as pd
                    df = pd.read_csv(csv, parse_dates=["date"])
                    if df.empty:
                        continue
                    print(f"Chart audit: charts missing in {where} -- drawing them", flush=True)
                    draw_standard_charts(df, label_dir.name, phase_dir, "Out-of-Sample" if oos else "")
                    report["drawn"].append(where)
                except Exception:
                    report["failed"].append(where)
                    print(f"Chart audit: FAILED for {where}\n{traceback.format_exc()}", flush=True)


def _audit_rolling(strategy_root: Path, report: dict) -> None:
    for tree in sorted(p for p in strategy_root.glob("rolling_validation*") if p.is_dir()):
        for label_dir in sorted(p for p in tree.iterdir() if p.is_dir()):
            targets = [
                (label_dir / "01_backtest" / "combined", False),
                (label_dir / "02_walk_forward" / "combined" / "in_sample", False),
                (label_dir / "02_walk_forward" / "combined" / "out_of_sample", True),
            ]
            for base, oos in targets:
                if not (base / "csv" / "all_windows.csv").exists():
                    continue
                report["checked"] += 1
                if _is_complete(base / "charts"):
                    continue
                where = f"{tree.name}/{label_dir.name}/{base.relative_to(label_dir).as_posix()}"
                try:
                    print(f"Chart audit: charts missing in {where} -- drawing them", flush=True)
                    if write_combined_outputs(base, label_dir.name, oos):
                        report["drawn"].append(where)
                except Exception:
                    report["failed"].append(where)
                    print(f"Chart audit: FAILED for {where}\n{traceback.format_exc()}", flush=True)


def audit(strategy_root: Path) -> dict:
    report = {"checked": 0, "drawn": [], "failed": []}
    if not strategy_root.is_dir():
        print(f"Chart audit: nothing to audit, {strategy_root} does not exist.")
        return report
    _audit_standard(strategy_root, report)
    _audit_rolling(strategy_root, report)
    return report


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else get_strategy_output_root()
    report = audit(root)
    print(f"\nChart audit of {root}: {report['checked']} chart folders checked, "
          f"{len(report['drawn'])} had missing charts and were redrawn, {len(report['failed'])} failed.")
    for w in report["failed"]:
        print(f"  WARNING: could not draw charts for {w}")
    return 0  # best-effort: never fail the pipeline over charts


if __name__ == "__main__":
    sys.exit(main())
