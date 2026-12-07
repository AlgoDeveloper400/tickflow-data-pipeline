"""Checks for the FTMO drawdown-per-stage recording (core/analysis/ftmo_simulator.py record_drawdown) and
its chart/table (core/analysis/ftmo_plots.py plot_stage_drawdowns). Expected numbers are worked out by
hand from tiny deterministic scenarios; the property checks pin the relationship between the recorded
depths and the FTMO breach rules. Recording must never change a simulation's results.

    python tests_python/test_ftmo_drawdowns.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from core.analysis.ftmo_plots import plot_stage_drawdowns, stage_drawdown_table
from core.analysis.ftmo_rules import FtmoConfig, FundedRules, StageRules
from core.analysis.ftmo_simulator import (
    OUTCOME_BREACHED,
    OUTCOME_PASSED,
    OUTCOME_TIMED_OUT,
    DayBlocks,
    simulate_funded_payouts,
    simulate_funnel,
    simulate_stage_attempts,
)
from test_ftmo_simulator import ScriptedRNG, Suite, _blocks


def stage_constant_day(t: Suite) -> None:
    # Every day: +2% close, worst point -1% of the day's start. Target 10%, min 4 days.
    # Balance 1.02^d, so the target is first reached on day 5 (1.02^5 = 1.1041).
    #   dip below start: day 1 worst point 0.99 -> 0.01; every later day stays above 1.0 -> 0.01 overall.
    #   peak-to-trough : (peak - 0.99*peak)/peak = 0.01 every day.
    #   worst day      : 1% of that day's start; biggest on day 5 (start 1.02^4) = 0.01 * 1.02^4.
    blocks = _blocks(day_net=[0.02], day_worst=[-0.01])
    rules = StageRules(profit_target_pct=10.0, max_daily_loss_pct=5.0, max_total_loss_pct=10.0, min_trading_days=4)
    res = simulate_stage_attempts(blocks, np.random.default_rng(0), 1, rules, 30, 9999, record_drawdown=True)
    t.eq(int(res.outcome[0]), OUTCOME_PASSED, "passes")
    t.eq(int(res.days_taken[0]), 5, "after 5 days")
    t.near(float(res.max_dd_from_start[0]), 0.01, 1e-9, "dip below start = 1% (day 1 only)")
    t.near(float(res.max_dd_peak[0]), 0.01, 1e-9, "peak-to-trough = 1%")
    t.near(float(res.max_day_loss[0]), 0.01 * 1.02 ** 4, 1e-9, "worst day = 1% of the day-5 start balance")


def stage_breach_depth(t: Suite) -> None:
    # One day: worst point -6% (below the 5% daily floor 0.95) -> breach, recorded at its full depth.
    blocks = _blocks(day_net=[-0.03], day_worst=[-0.06])
    rules = StageRules(profit_target_pct=10.0, max_daily_loss_pct=5.0, max_total_loss_pct=10.0, min_trading_days=4)
    res = simulate_stage_attempts(blocks, np.random.default_rng(0), 1, rules, 30, 9999, record_drawdown=True)
    t.eq(int(res.outcome[0]), OUTCOME_BREACHED, "breaches")
    t.near(float(res.max_dd_from_start[0]), 0.06, 1e-9, "dip below start = 6%")
    t.near(float(res.max_dd_peak[0]), 0.06, 1e-9, "peak-to-trough = 6%")
    t.near(float(res.max_day_loss[0]), 0.06, 1e-9, "worst day = 6%")


def stage_peak_vs_start(t: Suite) -> None:
    # Two scripted days, unreachable target so the attempt runs out the clock after 2 days.
    #   Day A: +10% close, worst point 0%   -> 1.0 -> 1.10 (worst point 1.0, no dip)
    #   Day B: -3% close, worst point -4%   -> start 1.10, worst 1.056, end 1.067
    # The account never goes below its start (1.0), so dip below start = 0, but it falls from the 1.10 high:
    #   peak-to-trough = (1.10 - 1.056) / 1.10 = 0.04 ; worst day = 1.10 - 1.056 = 0.044 (of the starting balance).
    blocks = _blocks(day_net=[0.10, -0.03], day_worst=[0.0, -0.04])
    rules = StageRules(profit_target_pct=1000.0, max_daily_loss_pct=5.0, max_total_loss_pct=50.0, min_trading_days=1)
    res = simulate_stage_attempts(blocks, ScriptedRNG([0, 1]), 1, rules, 2, 9999, record_drawdown=True)
    t.eq(int(res.outcome[0]), OUTCOME_TIMED_OUT, "runs out of days")
    t.near(float(res.max_dd_from_start[0]), 0.0, 1e-12, "never below the starting balance -> 0")
    t.near(float(res.max_dd_peak[0]), 0.04, 1e-9, "falls 4% from its 1.10 high")
    t.near(float(res.max_day_loss[0]), 0.044, 1e-9, "worst day is 4.4% of the starting balance")


def funded_constant(t: Suite) -> None:
    # Every day: +1% close, worst point -0.5% of the day's start. 2-day cycles, 3 cycles, balance resets to
    # 1000 after each payout, so every cycle is identical:
    #   day 1: start 1000, worst 995        -> floor 5/1000 = 0.005, peak 5/1000, day 5/1000
    #   day 2: start 1010, worst 1004.95    -> floor 0, peak (1010-1004.95)/1010 = 0.005, day 5.05/1000 = 0.00505
    blocks = _blocks(day_net=[0.01], day_worst=[-0.005])
    rules = FundedRules(max_daily_loss_pct=100.0, max_total_loss_pct=100.0, profit_split_pct=80.0,
                        payout_interval_trading_days=2, max_payout_cycles=3)
    res = simulate_funded_payouts(blocks, np.random.default_rng(0), 1, 1000.0, rules, 9999, record_drawdown=True)
    t.check(bool(res.cycle_ran.all()), "all 3 cycles ran")
    for c in range(3):
        t.near(float(res.cycle_dd_floor[0, c]), 0.005, 1e-9, f"cycle {c + 1} dip below account size")
        t.near(float(res.cycle_dd_peak[0, c]), 0.005, 1e-9, f"cycle {c + 1} peak-to-trough")
        t.near(float(res.cycle_dd_day[0, c]), 0.00505, 1e-9, f"cycle {c + 1} worst day")


def funded_breach_cycle(t: Suite) -> None:
    # Day 1 of cycle 1 drops 6% at its worst point: breaches the 5% daily limit. Later cycles never run.
    blocks = _blocks(day_net=[-0.03], day_worst=[-0.06])
    rules = FundedRules(max_daily_loss_pct=5.0, max_total_loss_pct=10.0, profit_split_pct=80.0,
                        payout_interval_trading_days=2, max_payout_cycles=3)
    res = simulate_funded_payouts(blocks, np.random.default_rng(0), 1, 1000.0, rules, 9999, record_drawdown=True)
    t.check(res.cycle_ran[0].tolist() == [True, False, False], f"only the breaching cycle ran, got {res.cycle_ran[0].tolist()}")
    t.near(float(res.cycle_dd_floor[0, 0]), 0.06, 1e-9, "breaching cycle recorded at its full 6% depth")
    t.near(float(res.cycle_dd_floor[0, 1]), 0.0, 1e-12, "cycles that never ran stay 0 (and are not flagged ran)")


def _random_blocks(seed: int = 3, n: int = 300) -> DayBlocks:
    r = np.random.default_rng(seed)
    net = r.normal(0.002, 0.012, n)
    worst = np.minimum(net, 0.0) - np.abs(r.normal(0, 0.006, n))
    return DayBlocks(day_net=net, day_worst=worst, day_gap=np.ones(n, dtype=np.int64), n_days=n, n_trades=n)


def _cfg() -> FtmoConfig:
    return FtmoConfig(
        account_sizes=[10000.0, 100000.0], n_sims=400, seed=7, max_days_per_attempt=90, max_challenge_attempts=5,
        max_inactivity_calendar_days=9999,
        stage1=StageRules(10.0, 5.0, 10.0, 4), stage2=StageRules(5.0, 5.0, 10.0, 4),
        funded=FundedRules(5.0, 10.0, 80.0, 10, 6),
    )


def recording_changes_nothing(t: Suite) -> None:
    blocks, cfg = _random_blocks(), _cfg()
    a = simulate_funnel(blocks, np.random.default_rng(11), 400, cfg)
    b = simulate_funnel(blocks, np.random.default_rng(11), 400, cfg, record_drawdown=True)
    t.check(np.array_equal(a.funded, b.funded) and np.array_equal(a.challenge_attempts, b.challenge_attempts)
            and a.stage_attempts_total == b.stage_attempts_total, "funnel results identical with recording on")
    pa = simulate_funded_payouts(blocks, np.random.default_rng(5), 400, 10000.0, cfg.funded, 9999, record_payout_history=True)
    pb = simulate_funded_payouts(blocks, np.random.default_rng(5), 400, 10000.0, cfg.funded, 9999, record_payout_history=True, record_drawdown=True)
    t.check(np.array_equal(pa.total_payout_usd, pb.total_payout_usd) and np.array_equal(pa.breached, pb.breached)
            and np.array_equal(pa.cycles_survived, pb.cycles_survived), "payout results identical with recording on")
    t.check(a.stage1_dd is None and a.stage2_dd is None and pa.cycle_dd_floor is None, "nothing recorded when not asked")


def depths_match_rules(t: Suite) -> None:
    blocks, cfg = _random_blocks(), _cfg()
    f = simulate_funnel(blocks, np.random.default_rng(11), 400, cfg, record_drawdown=True)
    for name, dd, rules in (("Stage 1", f.stage1_dd, cfg.stage1), ("Stage 2", f.stage2_dd, cfg.stage2)):
        passed = dd.outcome == OUTCOME_PASSED
        t.check(bool(passed.any()), f"{name}: some attempts pass")
        t.check(bool((dd.max_dd_from_start[passed] < rules.max_total_loss_pct / 100.0).all()), f"{name}: a passing attempt never reaches the total-loss floor")
        t.check(bool((dd.max_day_loss[passed] < rules.max_daily_loss_pct / 100.0).all()), f"{name}: a passing attempt never reaches the daily limit")
        breached = dd.outcome == OUTCOME_BREACHED
        deep = (dd.max_dd_from_start[breached] >= rules.max_total_loss_pct / 100.0 - 1e-12) | (dd.max_day_loss[breached] >= rules.max_daily_loss_pct / 100.0 - 1e-12)
        t.check(bool(deep.all()), f"{name}: every breached attempt reached a limit")
        t.check(bool((dd.max_dd_peak >= 0).all() and (dd.max_dd_from_start >= 0).all() and (dd.max_day_loss >= 0).all()), f"{name}: depths are never negative")
    t.eq(f.stage1_dd.outcome.size + f.stage2_dd.outcome.size, f.stage_attempts_total, "every attempt recorded exactly once")


def table_and_chart(t: Suite) -> None:
    blocks, cfg = _random_blocks(), _cfg()
    rng = np.random.default_rng(1)
    f = simulate_funnel(blocks, rng, cfg.n_sims, cfg, record_drawdown=True)
    payouts = {s: simulate_funded_payouts(blocks, rng, cfg.n_sims, s, cfg.funded, 9999, record_payout_history=True, record_drawdown=True)
               for s in cfg.account_sizes}
    tab = stage_drawdown_table(f, payouts, cfg)
    t.eq(len(tab), 6, "six groups: Stage 1/2 passed+all, Funded survived+all")
    g = tab.set_index("group")
    s1_all, s1_pass = g.loc["Stage 1 — all attempts"], g.loc["Stage 1 — passed"]
    t.near(float(s1_all["dip_below_start_mean_pct"]), float(f.stage1_dd.max_dd_from_start.mean() * 100), 1e-9, "table mean matches the raw arrays")
    t.check(float(s1_all["dip_below_start_mean_pct"]) >= float(s1_pass["dip_below_start_mean_pct"]) - 1e-9,
            "all attempts (incl. breached) are at least as deep on average as the passed ones")
    t.near(float(s1_all["dip_below_start_mean_usd_100000"]), float(s1_all["dip_below_start_mean_pct"]) / 100 * 100000, 1e-9, "dollars = % x account size")
    t.check(float(g.loc["Funded cycle — all cycles", "n"]) >= float(g.loc["Funded cycle — survived", "n"]), "survived cycles are a subset of all cycles")
    with tempfile.TemporaryDirectory() as tmp:
        p = plot_stage_drawdowns(f, payouts, cfg, "TEST", Path(tmp), "In-Sample")
        t.check(p is not None and p.exists(), "chart written")
        t.check((Path(tmp) / "TEST_in_sample_ftmo_stage_drawdowns.csv").exists(), "csv written")
        t.check(plot_stage_drawdowns(simulate_funnel(blocks, np.random.default_rng(1), 5, cfg), {}, cfg, "X", Path(tmp)) is None,
                "no chart when nothing was recorded")


def main() -> int:
    t = Suite("ftmo_drawdowns")
    for fn in (stage_constant_day, stage_breach_depth, stage_peak_vs_start, funded_constant, funded_breach_cycle,
               recording_changes_nothing, depths_match_rules, table_and_chart):
        fn(t)
    return 1 if t.finish() else 0


if __name__ == "__main__":
    sys.exit(main())
