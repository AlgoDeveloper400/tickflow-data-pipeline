"""Checks for core/reporting/monthly_recovery.py -- monthly profit and drawdown-recovery statistics.
Every expected number is worked out by hand from the tiny datasets below.

    python tests_python/test_monthly_recovery.py
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.reporting.drawdown_recovery import _prep
from core.reporting.monthly_recovery import (
    calendar_month_summary, monthly_table, plot_monthly_and_recovery, recovery_summary, recovery_table,
)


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

    # ---- monthly: Jan24 = 100-30, Feb24 empty, Mar24 = 50, Jan25 = 200, Feb25 = -50 ----
    trades = pd.DataFrame({
        "date": ["2024-01-10", "2024-01-20", "2024-03-05", "2025-01-15", "2025-02-01"],
        "pnl": [100.0, -30.0, 50.0, 200.0, -50.0],
    })
    df = _prep(trades)
    m = monthly_table(df)
    check(len(m) == 14, f"Jan 2024..Feb 2025 is 14 months, got {len(m)}")
    check(m["month"].iloc[0] == "2024-01" and m["month"].iloc[-1] == "2025-02", "span endpoints")
    near(m.loc[m["month"] == "2024-01", "profit_usd"].iloc[0], 70.0, "Jan 2024 profit")
    near(m.loc[m["month"] == "2024-02", "profit_usd"].iloc[0], 0.0, "empty Feb 2024 counts as $0")
    check(int(m.loc[m["month"] == "2024-02", "trades"].iloc[0]) == 0, "empty month has 0 trades")
    near(m["profit_usd"].sum(), df["pnl"].sum(), "monthly profits add up to total pnl")

    cal = calendar_month_summary(m).set_index("month")
    check(cal.loc["Jan", "n_months"] == 2, "two Januaries in span")
    near(cal.loc["Jan", "avg_profit_usd"], 135.0, "Jan avg (70 + 200) / 2")
    near(cal.loc["Feb", "avg_profit_usd"], -25.0, "Feb avg (0 + -50) / 2")
    check(cal.loc["Mar", "n_months"] == 1, "one March in span (Mar 2025 is past the data)")
    near(cal.loc["Mar", "avg_profit_usd"], 50.0, "Mar avg")
    near(cal.loc["Dec", "avg_profit_usd"], 0.0, "Dec 2024 is a $0 month inside the span")
    check(cal.loc["Jan", "profitable_months"] == 2 and cal.loc["Feb", "profitable_months"] == 0, "profitable month counts")

    # ---- recovery: equity 100, 60, 40, 70, 120, 110 on daily dates ----
    rec_trades = pd.DataFrame({
        "date": [f"2024-01-0{d}" for d in range(1, 7)],
        "pnl": [100.0, -40.0, -20.0, 30.0, 50.0, -10.0],
    })
    t = recovery_table(_prep(rec_trades))
    check(len(t) == 2, f"two episodes, got {len(t)}")
    e1, e2 = t.iloc[0], t.iloc[1]
    check(bool(e1["recovered"]) and not bool(e2["recovered"]), "first recovered, second still open")
    near(e1["depth_usd"], 60.0, "episode 1 depth (100 -> 40)")
    near(e1["recovery_profit_usd"], 80.0, "episode 1 recovery profit (40 -> 120)")
    near(e1["days_to_recover"], 2.0, "episode 1 days trough (Jan 3) -> new high (Jan 5)")
    near(e1["trades_to_recover"], 2.0, "episode 1 trades to recover")
    near(e1["days_underwater"], 4.0, "episode 1 days peak (Jan 1) -> new high (Jan 5)")
    near(e2["depth_usd"], 10.0, "episode 2 depth (120 -> 110)")
    check(math.isnan(e2["days_to_recover"]), "open episode has no recovery time")
    near(e2["days_open_so_far"], 0.0, "open episode: last date equals trough date")

    s = recovery_summary(t)
    check(s["episodes"] == 2 and s["recovered"] == 1 and s["still_open"] == 1, "summary counts")
    near(s["avg_recovery_profit_usd"], 80.0, "average ignores the open episode")
    near(s["avg_days_to_recover"], 2.0, "average days ignores the open episode")

    # ---- two recovered episodes -> real averages ----
    # equity 100, 50, 130 (rec), 100, 140 (rec): depths 50 and 30, recovery profits 80 and 40
    # days: trough Jan 2 -> Jan 3 = 1 day; trough Jan 4 -> Jan 5 = 1 day; use a gap for the second
    two = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-10"],
        "pnl": [100.0, -50.0, 80.0, -30.0, 40.0],
    })
    s2 = recovery_summary(recovery_table(_prep(two)))
    check(s2["recovered"] == 2 and s2["still_open"] == 0, "two recovered, none open")
    near(s2["avg_recovery_profit_usd"], 60.0, "avg recovery profit (80 + 40) / 2")
    near(s2["avg_depth_usd"], 40.0, "avg depth (50 + 30) / 2")
    near(s2["avg_days_to_recover"], 3.5, "avg days (1 + 6) / 2")
    near(s2["longest_days_to_recover"], 6.0, "longest recovery")

    # ---- charts really get written (including a no-drawdown dataset) ----
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        res = plot_monthly_and_recovery(trades, "TEST", out)
        check(res is not None and res["monthly_chart"].exists() and res["recovery_chart"].exists(), "charts written")
        check((out / "TEST_monthly_profit.csv").exists(), "monthly csv written")
        check((out / "TEST_monthly_profit_by_calendar_month.csv").exists(), "calendar-month csv written")
        check((out / "TEST_drawdown_recovery_stats.csv").exists(), "recovery csv written")
        up = pd.DataFrame({"date": ["2024-01-01", "2024-02-01", "2024-03-01"], "pnl": [10.0, 10.0, 10.0]})
        res2 = plot_monthly_and_recovery(up, "UP", out, title_suffix="Out-of-Sample")
        check(res2 is not None and (out / "UP_out_of_sample_drawdown_recovery_stats.png").exists(),
              "no-drawdown data still gets both charts")
        check(plot_monthly_and_recovery(pd.DataFrame(columns=["date", "pnl"]), "NONE", out) is None, "empty -> None")

    print(f"monthly_recovery: {checks - failures}/{checks} checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
