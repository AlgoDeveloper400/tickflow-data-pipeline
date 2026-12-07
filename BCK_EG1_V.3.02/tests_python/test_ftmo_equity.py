"""Checks for core/analysis/ftmo_equity.py -- the equity-aware FTMO risk analysis. Expected numbers are worked out by hand
from tiny scenarios (3-4 point paths over 100-150 seconds), never taken from the function's own output.

    python tests_python/test_ftmo_equity.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from core.analysis import ftmo_equity as fe
from core.analysis.ftmo_rules import FtmoConfig, FundedRules, StageRules

failures = 0
checks = 0


def check(cond, what):
    global failures, checks
    checks += 1
    if not cond:
        failures += 1
        print(f"  FAIL: {what}")


def near(got, want, what, tol=1e-9):
    check(abs(got - want) <= tol * max(1.0, abs(want)), f"{what} -- got {got!r}, expected {want!r}")


def trade(start: str, secs: float, path: str, pnl: float, **extra) -> dict:
    t0 = pd.Timestamp(start)
    return {"actual_entry_time": t0.isoformat(), "actual_exit_time": (t0 + pd.Timedelta(seconds=secs)).isoformat(),
            "pnl": pnl, "open_pnl_path": path, **extra}


def cfg(n_sims=300) -> FtmoConfig:
    return FtmoConfig(account_sizes=[10000.0], n_sims=n_sims, seed=5, max_days_per_attempt=60, max_challenge_attempts=4,
                      max_inactivity_calendar_days=9999, stage1=StageRules(10.0, 5.0, 10.0, 4), stage2=StageRules(5.0, 5.0, 10.0, 4),
                      funded=FundedRules(5.0, 10.0, 80.0, 10, 3))


def overlap_scenario(t: str):
    # A: 0 -> -100 -> +50 (closes +50).  B: 0 -> -150 -> -150 (closes -150).  Same 100 s, so at t = 50 BOTH are open.
    return pd.DataFrame([trade(t, 100, "0|-100|50", 50.0), trade(t, 100, "0|-150|-150", -150.0)])


def main() -> int:
    # ---- 1. floating losses of simultaneous positions add up; the closed-trade view misses it ----
    df = overlap_scenario("2024-03-01 10:00:00")
    tl = fe.equity_timeline(df)
    check(tl.t.tolist() == [tl.t[0], tl.t[0] + 50, tl.t[0] + 100], "grid: entry, midpoint, exit")
    near(float(tl.equity[0]), 0.0, "equity at entry")
    near(float(tl.equity[1]), -250.0, "equity mid-trade = -100 + -150, both open")
    near(float(tl.equity[2]), -100.0, "equity at exit = +50 - 150 realised")
    check(tl.n_open.tolist() == [2, 2, 0], f"positions open, got {tl.n_open.tolist()}")
    d = fe.daily_equity_table(df)
    check(len(d) == 1, "one trading day")
    r = d.iloc[0]
    near(r["worst_usd"], -250.0, "day's worst equity point")
    near(r["closed_worst_usd"], -100.0, "closed-trade running sum only reaches -100 (A then B close)")
    near(r["close_usd"], -100.0, "day close")
    near(r["realized_usd"], -100.0, "realised result")
    check(r["max_open"] == 2, "two positions open at once")

    # ---- 2. limit usage on a 10,000 account: 5% = 500 allowance, 3% = 300 ----
    s = fe.risk_summary(d, df, 10_000.0, cfg())
    near(s["daily_two_step_allowance_usd"], 500.0, "2-Step allowance")
    near(s["daily_two_step_closed_max_used_pct"], 20.0, "closed view uses 100 of 500")
    near(s["daily_two_step_equity_max_used_pct"], 50.0, "live equity uses 250 of 500")
    near(s["daily_one_step_equity_max_used_pct"], 250.0 / 300.0 * 100.0, "live equity uses 250 of the 300 1-Step allowance")
    check(s["daily_one_step_equity_days_over_80pct"] == 1 and s["daily_one_step_closed_days_over_80pct"] == 0, "only the live view crosses 80% (1-Step)")
    check(s["daily_one_step_equity_breach_days"] == 0, "no breach")
    near(s["lowest_equity_pct_of_initial"], -2.5, "lowest equity vs the starting balance")
    near(s["max_fall_below_highest_balance_pct"], 2.5, "fall below the highest balance (still the start)")
    check(s["max_positions_open_at_once"] == 2, "summary: positions open")

    # ---- 3. a round trip: +500 at the best point, closes -110 ----
    rt = pd.DataFrame([trade("2024-03-04 14:00:00", 150, "0|500|0|-100", -110.0)])
    d2 = fe.daily_equity_table(rt)
    near(d2.iloc[0]["peak_usd"], 500.0, "peak")
    near(d2.iloc[0]["close_usd"], -110.0, "close is the net pnl")
    s2 = fe.risk_summary(d2, rt, 10_000.0, cfg())
    check(s2["days_peak_ge_5pct"] == 1 and s2["days_peak_ge_5pct_closed_at_or_below_zero"] == 1, "a +5% peak that closed at -110 is a round trip")
    check(s2["days_peak_ge_1pct"] == 1 and s2["days_peak_ge_5pct"] == 1, "counted at every threshold it reached")
    ep = fe.profit_reversal_episodes(rt, 10_000.0)
    check(len(ep) == 1, "one reversal episode")
    near(ep.iloc[0]["profit_at_peak_usd"], 500.0, "profit made at the high")
    near(ep.iloc[0]["depth_usd"], 610.0, "500 -> -110 is a 610 fall")
    near(ep.iloc[0]["depth_pct_of_initial"], 6.1, "6.1% of a 10,000 account")
    near(ep.iloc[0]["hours_peak_to_trough"], 100.0 / 3600.0, "100 seconds from the high to the bottom")

    # ---- 4. two days: day 2 is measured against the balance it STARTED with ----
    two = pd.DataFrame([trade("2024-03-01 10:00:00", 60, "0|100", 100.0), trade("2024-03-04 10:00:00", 100, "0|-40|10", 10.0)])
    d3 = fe.daily_equity_table(two)
    check(len(d3) == 2, "two trading days")
    near(d3.iloc[1]["start_balance_usd"], 100.0, "day 2 starts at the 100 closed so far")
    near(d3.iloc[1]["worst_usd"], -40.0, "worst vs the day's starting balance, not the account start")
    near(d3.iloc[1]["peak_usd"], 10.0, "best point")
    blocks = fe.day_blocks_from_daily(d3, 10_000.0, equity_basis=True)
    check(blocks.day_gap.tolist() == [1, 3], f"calendar gap Mar 1 -> Mar 4 is 3 days, got {blocks.day_gap.tolist()}")
    near(float(blocks.day_net[1]), 10.0 / 10_000.0, "block net = realised / initial")
    near(float(blocks.day_worst[1]), -40.0 / 10_000.0, "block worst = live worst / initial")

    # ---- 5. windows are independent histories, never summed ----
    w = pd.concat([pd.DataFrame([trade("2024-03-01 10:00:00", 60, "0|-100", -100.0)]).assign(window_id=0),
                   pd.DataFrame([trade("2024-03-01 10:00:00", 60, "0|-100", -100.0)]).assign(window_id=1)], ignore_index=True)
    dw = fe.daily_equity_table(w, "window_id")
    check(len(dw) == 2 and dw["worst_usd"].tolist() == [-100.0, -100.0], f"two windows, each -100 (not -200), got {dw['worst_usd'].tolist()}")
    dsum = fe.daily_equity_table(w)
    near(dsum.iloc[0]["worst_usd"], -200.0, "without window ids the same trades WOULD be summed (why window ids matter)")
    bw = fe.day_blocks_from_daily(dw, 10_000.0, True)
    check(bw.day_gap.tolist() == [1, 1], "a window boundary is never a trading gap")

    # ---- 6. a position carried over midnight: split by day, floating P&L carried in ----
    mid = pd.DataFrame([trade("2024-03-01 23:59:00", 120, "0|-50|-100", -100.0)])
    dm = fe.daily_equity_table(mid)
    check(len(dm) == 2, f"split over two days, got {len(dm)}")
    near(dm.iloc[0]["worst_usd"], 0.0, "day 1 ends flat in equity terms before the dip")
    near(dm.iloc[1]["worst_usd"], -100.0, "day 2 sees the whole loss")
    near(dm.iloc[1]["realized_usd"], -100.0, "realised on day 2")

    # ---- 7. unusable rows are skipped, not fatal; missing columns are reported ----
    bad = pd.concat([overlap_scenario("2024-03-01 10:00:00"), pd.DataFrame([trade("2024-03-01 11:00:00", 60, "not|numbers", 5.0)])], ignore_index=True)
    check(len(fe.daily_equity_table(bad)) == 1 and fe.equity_timeline(bad) is not None, "a row with an unparseable path is skipped")
    check(fe.equity_timeline(pd.DataFrame([trade("2024-03-01 11:00:00", 60, "5", 5.0)])) is None, "a one-point path is unusable")
    check(not fe.has_equity_data(pd.DataFrame({"pnl": [1.0]})) and not fe.has_equity_data(None), "missing columns -> no equity analysis")
    with tempfile.TemporaryDirectory() as tmp:
        check(fe.run_equity_risk(pd.DataFrame({"pnl": [1.0]}), 10_000.0, cfg(), "X", tmp) is None, "run_equity_risk skips old trade files")

    # ---- 8. Monte Carlo: equity basis can only be as good as or worse than the closed basis (same seed, same days) ----
    rng = np.random.default_rng(2)
    rows = []
    for k in range(60):
        day = pd.Timestamp("2024-01-02") + pd.Timedelta(days=k)
        for j in range(int(rng.integers(1, 4))):
            start = day + pd.Timedelta(hours=10 + 2 * j)
            peak, low = float(rng.uniform(0, 300)), float(-rng.uniform(0, 250))
            final = float(rng.normal(60, 120))
            rows.append(trade(start.isoformat(), 400, f"0|{peak:.2f}|{low:.2f}|{final:.2f}", final))
    many = pd.DataFrame(rows)
    dm_ = fe.daily_equity_table(many)
    bc, be = fe.day_blocks_from_daily(dm_, 10_000.0, False), fe.day_blocks_from_daily(dm_, 10_000.0, True)
    check(bool((bc.day_worst <= np.minimum(bc.day_net, 0) + 1e-12).all() and (be.day_worst <= np.minimum(be.day_net, 0) + 1e-12).all()),
          "block invariant: worst <= 0 and worst <= net")
    check(np.array_equal(bc.day_net, be.day_net), "both bases use identical day results")
    mc = fe.monte_carlo_comparison(dm_, 10_000.0, cfg())
    check(mc["stage1_pass_rate_equity"] <= mc["stage1_pass_rate_closed"] + 1e-12, f"equity basis never passes more often, got {mc}")
    check(all(0.0 <= v <= 1.0 for v in mc.values()), "rates are probabilities")

    # ---- 9. files and chart ----
    with tempfile.TemporaryDirectory() as tmp:
        p = fe.run_equity_risk(many, 10_000.0, cfg(), "TEST", tmp, title_suffix="In-Sample")
        out = Path(tmp)
        check(p is not None and p.exists(), "chart written")
        for name in ("ftmo_equity_daily", "ftmo_equity_reversals", "ftmo_equity_summary"):
            check((out / f"TEST_in_sample_{name}.csv").exists(), f"{name}.csv written")
        summ = pd.read_csv(out / "TEST_in_sample_ftmo_equity_summary.csv")
        check(int(summ.loc[0, "days"]) == len(dm_), "summary csv carries the day count")

    print(f"ftmo_equity: {checks - failures}/{checks} checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
