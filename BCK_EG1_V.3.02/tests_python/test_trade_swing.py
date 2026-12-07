"""Checks for core/reporting/trade_swing.py -- the intra-trade profit swing chart.
Expected numbers are worked out by hand (R = open P&L / risk_usd, so -1R is the stop).

    python tests_python/test_trade_swing.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.reporting.trade_swing import has_swing_data, plot_trade_swing, swing_summary, swing_table


def _path(*vals_every_step):
    """21-point path string from 21 numbers."""
    assert len(vals_every_step) == 21
    return "|".join(f"{v:.2f}" for v in vals_every_step)


def main() -> int:
    failures = 0
    checks = 0

    def check(cond, what):
        nonlocal failures, checks
        checks += 1
        if not cond:
            failures += 1
            print(f"  FAIL: {what}")

    def near(got, want, what, tol=1e-9):
        check(abs(got - want) <= tol, f"{what} -- got {got!r}, expected {want!r}")

    # Trade A: winner. risk 20. dips to -2 ($-0.1R), peaks +40 (2R), closes +34.5 net.
    a = _path(*([-2.0] * 5 + [9.5] * 8 + [28.5] * 7 + [40.5]))
    # Trade B: loser through the stop. risk 20. peaks +8.5, ends -21.5 (past -1R), closes -27.5 net.
    b = _path(*([-2.0] * 5 + [8.5] * 8 + [-11.5] * 7 + [-21.5]))
    # Trade C: unusable (no risk) -> must be dropped. Trade D: unparseable path -> dropped.
    df = pd.DataFrame(
        {
            "pnl": [34.5, -27.5, 10.0, 5.0],
            "exit_reason": ["Take profit", "Stop loss", "Take profit", "Take profit"],
            "mae_usd": [-2.0, -21.5, -1.0, -1.0],
            "mfe_usd": [40.5, 8.5, 5.0, 5.0],
            "risk_usd": [20.0, 20.0, 0.0, 20.0],
            "open_pnl_path": [a, b, a, "oops|not|numbers"],
        }
    )
    check(has_swing_data(df), "has_swing_data sees the new columns")
    check(not has_swing_data(df.drop(columns=["open_pnl_path"])), "has_swing_data is False without them")

    swing, path_r, path_usd = swing_table(df)
    check(len(swing) == 2 and path_r.shape == (2, 21) and path_usd.shape == (2, 21),
          "no-risk and unparseable trades are dropped; 21 points kept")
    near(swing["mae_usd"].iloc[0], -2.0, "A: worst dip in dollars is passed through")
    near(swing["mfe_usd"].iloc[0], 40.5, "A: best peak in dollars is passed through")
    near(swing["final_usd"].iloc[0], 34.5, "A: net result in dollars = pnl")
    near(swing["final_usd"].iloc[1], -27.5, "B: net result in dollars = pnl")
    near(path_usd[0, 20], 40.5, "A dollar path ends at the exit mark")
    near(path_usd[1, 13], -11.5, "B dollar path step 13")
    near(swing["mae_r"].iloc[0], -0.1, "A: worst dip = -2 / 20 = -0.1R")
    near(swing["mfe_r"].iloc[0], 2.025, "A: best peak = 40.5 / 20 = 2.025R")
    near(swing["final_r"].iloc[0], 1.725, "A: net result = 34.5 / 20 = 1.725R")
    near(swing["mae_r"].iloc[1], -1.075, "B: worst dip = -21.5 / 20 = -1.075R (through the stop)")
    near(swing["mfe_r"].iloc[1], 0.425, "B: best peak = 8.5 / 20 = 0.425R")
    near(swing["final_r"].iloc[1], -1.375, "B: net result = -27.5 / 20 = -1.375R")
    check(bool(swing["is_win"].iloc[0]) and not bool(swing["is_win"].iloc[1]), "win/loss flags follow net pnl")
    near(path_r[0, 20], 2.025, "A path ends at the exit mark in R")
    near(path_r[1, 13], -0.575, "B path step 13 = -11.5 / 20")

    summ = swing_summary(swing).set_index("group")
    near(summ.loc["All trades", "avg_mae_r"], (-0.1 - 1.075) / 2, "summary: average worst dip")
    near(summ.loc["All trades", "avg_mfe_r"], (2.025 + 0.425) / 2, "summary: average best peak")
    near(summ.loc["All trades", "avg_swing_range_r"], ((2.025 + 0.1) + (0.425 + 1.075)) / 2, "summary: avg MFE - MAE")
    near(summ.loc["All trades", "avg_giveback_r"], ((2.025 - 1.725) + (0.425 + 1.375)) / 2, "summary: avg MFE - final")
    near(summ.loc["All trades", "pct_touched_minus_1r"], 50.0, "summary: 1 of 2 trades went to -1R or worse")
    check({"Winners", "Losers", "Exit: Take profit", "Exit: Stop loss"} <= set(summ.index), "summary has every group")
    near(summ.loc["All trades", "avg_mae_usd"], (-2.0 - 21.5) / 2, "summary: average worst dip in dollars")
    near(summ.loc["All trades", "avg_mfe_usd"], (40.5 + 8.5) / 2, "summary: average best peak in dollars")
    near(summ.loc["All trades", "avg_final_usd"], (34.5 - 27.5) / 2, "summary: average net result in dollars")
    near(summ.loc["All trades", "avg_swing_range_usd"], ((40.5 + 2.0) + (8.5 + 21.5)) / 2, "summary: avg MFE - MAE in dollars")
    near(summ.loc["All trades", "avg_giveback_usd"], ((40.5 - 34.5) + (8.5 + 27.5)) / 2, "summary: avg MFE - final in dollars")
    near(summ.loc["All trades", "avg_risk_usd"], 20.0, "summary: average risk in dollars")

    with tempfile.TemporaryDirectory() as tmp:
        png = plot_trade_swing(df, "TEST", tmp, title_suffix="Out-of-Sample")
        check(png is not None and Path(png).exists() and Path(png).stat().st_size > 10_000, "dashboard PNG written")
        check((Path(tmp) / "TEST_out_of_sample_trade_swing_usd.png").exists(), "dollar dashboard PNG written too")
        check((Path(tmp) / "TEST_out_of_sample_trade_swing_summary.csv").exists(), "summary CSV written")
        check(plot_trade_swing(df.drop(columns=["open_pnl_path"]), "TEST", tmp) is None,
              "an old trades file without the columns is skipped, not an error")
        check(plot_trade_swing(df.iloc[0:0], "TEST", tmp) is None, "an empty frame is skipped")

    if failures:
        print(f"trade_swing: {failures} of {checks} check(s) FAILED.")
        return 1
    print(f"trade_swing: {checks} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
