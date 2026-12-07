"""Checks for core/reporting/chart_audit.py -- the end-of-run "no folder is left without charts" pass.
Hermetic: temporary folders and a recorder standing in for the real plotting, so only the audit's
decisions (what counts as missing, what is left alone) are tested.

    python tests_python/test_chart_audit.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.reporting.chart_audit as ca


def main() -> int:
    failures = 0
    checks = 0

    def check(cond, what):
        nonlocal failures, checks
        checks += 1
        if not cond:
            failures += 1
            print(f"  FAIL: {what}")

    drawn_standard: list[tuple[str, str, str]] = []
    drawn_rolling: list[tuple[str, bool]] = []

    def fake_standard(df, label, out_dir, title_suffix=""):
        drawn_standard.append((Path(out_dir).parts[-3] + "/" + Path(out_dir).parts[-1], label, title_suffix))
        if label == "BOOM":
            raise RuntimeError("simulated plotting crash")

    def fake_rolling(base, label, oos):
        drawn_rolling.append((Path(base).as_posix().split("/MULTI_ROLLING_VALIDATION/")[-1], oos))
        return True

    ca.draw_standard_charts = fake_standard
    ca.write_combined_outputs = fake_rolling

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "StrategyX"
        rows = pd.DataFrame({"date": ["2024-01-02"], "pnl": [1.0]})

        def trades(tree, label, phase):
            d = root / tree / label / phase
            d.mkdir(parents=True)
            rows.to_csv(d / ("trades_out_of_sample.csv" if phase == "out_of_sample" else "trades.csv"), index=False)
            return d

        def dashboard(d):
            """A fully drawn folder: the dashboard plus every other chart the audit requires."""
            for g in ca.REQUIRED_GLOBS:
                (d / g.replace("*", "L_")).write_bytes(b"png")

        # standard tree: complete / iceberg with nothing / coin-flip half-drawn (PNG but no dashboard)
        dashboard(trades("standard", "MULTI_BACKTEST", "in_sample"))
        trades("standard_iceberg", "MULTI_BACKTEST", "in_sample")
        trades("standard_iceberg", "MULTI_BACKTEST", "out_of_sample")
        (trades("standard_coin_flip", "MULTI_BACKTEST", "in_sample") / "x_equity_curve.png").write_bytes(b"png")
        dashboard(trades("standard_coin_flip", "MULTI_BACKTEST", "out_of_sample"))
        # results from before the monthly/recovery/regime charts existed: dashboard only -> redrawn to add them
        (trades("standard_old", "MULTI_BACKTEST", "in_sample") / "L_trade_analysis_dashboard.png").write_bytes(b"png")
        # an empty trades file is skipped, a crashing folder is reported not fatal
        d_empty = root / "standard_iceberg" / "EMPTYLBL" / "in_sample"
        d_empty.mkdir(parents=True)
        pd.DataFrame({"date": [], "pnl": []}).to_csv(d_empty / "trades.csv", index=False)
        trades("standard_iceberg", "BOOM", "backtest")
        # a folder with no trades file at all is not this audit's business
        (root / "standard_iceberg" / "NOTRADES" / "in_sample").mkdir(parents=True)

        # rolling: combined with charts / combined without / per-window csv (never audited)
        base = root / "rolling_validation" / "MULTI_ROLLING_VALIDATION"
        for sub in ("01_backtest/combined", "02_walk_forward/combined/in_sample", "02_walk_forward/combined/out_of_sample"):
            (base / sub / "csv").mkdir(parents=True)
            (base / sub / "csv" / "all_windows.csv").write_text("date\n")
        (base / "01_backtest/combined/charts").mkdir()
        dashboard(base / "01_backtest/combined/charts")
        (base / "01_backtest/by_window/000/csv").mkdir(parents=True)
        (base / "01_backtest/by_window/000/csv/trades.csv").write_text("date\n")

        report = ca.audit(root)

        drawn_dirs = sorted(d for d, _, _ in drawn_standard if not d.startswith("BOOM"))
        check("standard_iceberg/in_sample" in drawn_dirs and "standard_iceberg/out_of_sample" in drawn_dirs,
              "an iceberg folder with no charts is redrawn (both phases)")
        check("standard_coin_flip/in_sample" in drawn_dirs, "a half-drawn folder (PNG but no dashboard) is redrawn")
        check("standard_coin_flip/out_of_sample" not in drawn_dirs and "standard/in_sample" not in drawn_dirs,
              "complete folders are left untouched")
        check("standard_old/in_sample" in drawn_dirs, "an old folder with only the dashboard is redrawn to get the newer charts")
        check(any(s == "Out-of-Sample" for _, _, s in drawn_standard), "out-of-sample folders get the Out-of-Sample title suffix")
        check(not any("EMPTYLBL" in l for _, l, _ in drawn_standard), "an empty trades file is skipped")
        check(not any("NOTRADES" in l for _, l, _ in drawn_standard), "a folder without a trades file is ignored")
        check(any("BOOM" in w for w in report["failed"]) and len(report["failed"]) == 1,
              "a plotting crash is recorded as a failure, not raised")
        check(sorted(drawn_rolling) == [("02_walk_forward/combined/in_sample", False),
                                        ("02_walk_forward/combined/out_of_sample", True)],
              "rolling combined folders without charts are redrawn; the one with charts and by_window/ are not")
        # checked = 8 standard (complete, old, 2 iceberg, 2 coin-flip, empty, BOOM) + 3 rolling combined
        check(report["checked"] == 11, f"checked count is right (got {report['checked']})")
        # redrawn = 4 standard (2 iceberg + half-drawn coin-flip + old) + 2 rolling; empty skipped, BOOM failed
        check(len(report["drawn"]) == 6, f"six folders were redrawn (got {len(report['drawn'])})")

        check(ca.audit(Path(tmp) / "nope")["checked"] == 0, "a missing strategy folder is a no-op")

    if failures:
        print(f"chart_audit: {failures} of {checks} check(s) FAILED.")
        return 1
    print(f"chart_audit: {checks} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
