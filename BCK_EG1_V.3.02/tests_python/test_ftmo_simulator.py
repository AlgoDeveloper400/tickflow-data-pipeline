"""Hand-computed regression checks for core/analysis/ftmo_simulator.py.

Same philosophy as the C++ regression suite (tests/): every expected number
here is worked out independently by hand (or, for build_daily_blocks, from a
plain-Python re-derivation of the calendar arithmetic) -- never copied from
the function under test's own output. Run directly:

    python tests_python/test_ftmo_simulator.py

Exits non-zero on any failure. This exists specifically because the daily-
loss-floor formula shipped wrong on the first pass (relative-to-current-
balance instead of FTMO's real fixed-dollar-of-initial rule) and was only
caught by hand-checking against FTMO's own documentation after the fact --
these tests pin that fix (and the inactivity-rule addition that followed it)
so neither regresses silently.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from core.analysis.ftmo_plots import _cumulative_payout_horizons
from core.analysis.ftmo_rules import FtmoConfig, FundedRules, StageRules
from core.analysis.ftmo_simulator import (
    BREACH_INACTIVITY,
    BREACH_LOSS_LIMIT,
    DayBlocks,
    OUTCOME_BREACHED,
    OUTCOME_INACTIVITY,
    OUTCOME_PASSED,
    build_daily_blocks,
    simulate_funded_payouts,
    simulate_funnel,
    simulate_stage_attempts,
)


class Suite:
    def __init__(self, name: str):
        self.name = name
        self.checks = 0
        self.failures = 0
        print(f"\n--- {name} ---")

    def check(self, condition: bool, what: str) -> None:
        self.checks += 1
        if not condition:
            self.failures += 1
            print(f"  FAIL: {what}")

    def eq(self, got, want, what: str) -> None:
        self.check(got == want, f"{what} -- got {got}, expected {want}")

    def near(self, got: float, want: float, tol: float, what: str) -> None:
        ok = abs(got - want) <= tol * max(1.0, abs(want))
        self.check(ok, f"{what} -- got {got}, expected {want} (tol {tol})")

    def finish(self) -> int:
        if self.checks == 0:
            print(f"  FAIL: {self.name} ran zero checks")
            return 1
        if self.failures == 0:
            print(f"{self.name}: {self.checks} checks passed.")
        else:
            print(f"{self.name}: {self.failures} of {self.checks} check(s) FAILED.")
        return self.failures


class ScriptedRNG:
    """Stand-in for np.random.Generator supporting only the .integers(low,
    high, size) call the simulator actually makes -- returns one
    pre-programmed draw per call, so a multi-day scenario is fully
    deterministic instead of depending on a real seed's draw order."""

    def __init__(self, sequence):
        self._queue = list(sequence)

    def integers(self, low, high, size=None):
        if not self._queue:
            raise AssertionError("ScriptedRNG ran out of programmed draws")
        idx = self._queue.pop(0)
        arr = np.asarray(idx, dtype=np.int64)
        if size is not None and arr.shape != (size,):
            if arr.ndim == 0:
                return np.full(size, int(arr), dtype=np.int64)
            raise AssertionError(f"ScriptedRNG shape mismatch: got {arr.shape}, want ({size},)")
        return arr


def _blocks(day_net, day_worst, day_gap=None) -> DayBlocks:
    n = len(day_net)
    return DayBlocks(
        day_net=np.asarray(day_net, dtype=np.float64),
        day_worst=np.asarray(day_worst, dtype=np.float64),
        day_gap=np.asarray(day_gap if day_gap is not None else [1] * n, dtype=np.int64),
        n_days=n,
        n_trades=n,
    )


def run_daily_loss_is_fixed_dollar_check(t: Suite) -> None:
    # The exact regression this file exists for: a fixed-dollar daily-loss
    # allowance (5% of the ORIGINAL balance) is stricter than a naive "5% of
    # today's balance" once the account has grown -- these two numbers are
    # engineered to disagree so a reversion to the wrong formula flips the
    # verdict, not just shifts a number slightly.
    #   Day 1: +50% (no dip) -> balance 1.0 -> 1.50.
    #   Day 2: worst point 1.44 (a -4% intraday dip off day 2's 1.50 start).
    #     Fixed-dollar floor (correct):  1.50 - 0.05*1.0 = 1.45  -> 1.44 <= 1.45 -> BREACH.
    #     Relative floor (the old bug): 1.50 * (1-0.05) = 1.425 -> 1.44 >  1.425 -> would NOT breach.
    blocks = _blocks(day_net=[0.50, -0.04], day_worst=[0.0, -0.04])
    rules = StageRules(profit_target_pct=1000.0, max_daily_loss_pct=5.0, max_total_loss_pct=50.0, min_trading_days=1)
    rng = ScriptedRNG([0, 1])

    res = simulate_stage_attempts(blocks, rng, n_attempts=1, rules=rules, max_days=10, max_inactivity_calendar_days=9999)

    t.eq(int(res.outcome[0]), OUTCOME_BREACHED, "day-2 worst point (1.44) breaches the fixed-dollar daily floor (1.45)")
    t.eq(int(res.days_taken[0]), 2, "breach recorded on day 2, not day 1")
    t.near(float(res.final_return_pct[0]), (1.44 - 1.0), 1e-9, "final return matches the day-2 worst point exactly")


def run_total_loss_is_static_check(t: Suite) -> None:
    # -3%/day for 4 straight days: 0.97^1=0.97, ^2=0.9409, ^3=0.912673,
    # ^4=0.885293 <= 0.90 total-loss floor -> breach on day 4, not day 3.
    # max_daily_loss_pct=100 makes the daily check unreachable (floor goes
    # negative), isolating the total-loss check.
    blocks = _blocks(day_net=[-0.03], day_worst=[-0.03])
    rules = StageRules(profit_target_pct=1000.0, max_daily_loss_pct=100.0, max_total_loss_pct=10.0, min_trading_days=1)
    rng = np.random.default_rng(0)  # only 1 possible day in the pool -> draw is irrelevant

    res = simulate_stage_attempts(blocks, rng, n_attempts=1, rules=rules, max_days=10, max_inactivity_calendar_days=9999)

    t.eq(int(res.outcome[0]), OUTCOME_BREACHED, "static 10% total-loss floor breached")
    t.eq(int(res.days_taken[0]), 4, "breach lands on day 4 (0.97^4 = 0.8853 <= 0.90), not day 3 (0.9127 > 0.90)")
    t.near(float(res.final_return_pct[0]), 0.885293 - 1.0, 1e-5, "final return matches 0.97^4 - 1")


def run_pass_requires_min_trading_days_check(t: Suite) -> None:
    # +50%/day: balance already clears a 10% target after day 1, but
    # min_trading_days=3 must still gate the PASS to day 3.
    blocks = _blocks(day_net=[0.50], day_worst=[0.0])
    rules = StageRules(profit_target_pct=10.0, max_daily_loss_pct=100.0, max_total_loss_pct=100.0, min_trading_days=3)
    rng = np.random.default_rng(0)

    res = simulate_stage_attempts(blocks, rng, n_attempts=1, rules=rules, max_days=10, max_inactivity_calendar_days=9999)

    t.eq(int(res.outcome[0]), OUTCOME_PASSED, "target cleared and min_trading_days met -> PASSED")
    t.eq(int(res.days_taken[0]), 3, "PASS gated to day 3 by min_trading_days despite target being met on day 1")


def run_inactivity_breach_check(t: Suite) -> None:
    # Day 0: ordinary +1% day, gap 1 (no inactivity risk).
    # Day 1: same +1% pnl, but a 90-calendar-day gap since the previous real
    # trading day -- must breach on GAP alone, with nothing to do with
    # loss/profit (net is positive, no intraday dip).
    blocks = _blocks(day_net=[0.01, 0.01], day_worst=[0.0, 0.0], day_gap=[1, 90])
    rules = StageRules(profit_target_pct=1000.0, max_daily_loss_pct=5.0, max_total_loss_pct=10.0, min_trading_days=1)

    rng = ScriptedRNG([0, 1])
    res = simulate_stage_attempts(blocks, rng, n_attempts=1, rules=rules, max_days=10, max_inactivity_calendar_days=60)
    t.eq(int(res.outcome[0]), OUTCOME_INACTIVITY, "a 90-day gap breaches a 60-day inactivity limit")
    t.eq(int(res.days_taken[0]), 2, "inactivity breach recorded on day 2 (the day the gap was drawn)")

    # Same exact scenario, but the limit is raised past the gap -> must NOT
    # breach (max_days=2 so the attempt ends right after day 2, needing no
    # further scripted draws).
    rng2 = ScriptedRNG([0, 1])
    res2 = simulate_stage_attempts(blocks, rng2, n_attempts=1, rules=rules, max_days=2, max_inactivity_calendar_days=100)
    t.check(int(res2.outcome[0]) != OUTCOME_INACTIVITY, "raising the limit past the gap (100 > 90) must NOT breach")


def run_build_daily_blocks_gap_check(t: Suite) -> None:
    # 2024 is a leap year. Jan 1 -> Jan 5 = 4 days. Jan 5 -> Mar 1: Jan 5 ->
    # Feb 5 is 31 days (January has 31 days), Feb 5 -> Mar 5 is 29 days
    # (leap February), so Jan 5 -> Mar 5 = 60 days, and Mar 5 -> Mar 1 is -4,
    # giving Jan 5 -> Mar 1 = 56 days. Computed independently of pandas here.
    df = pd.DataFrame({
        "date": ["2024-01-01", "2024-01-01", "2024-01-05", "2024-03-01"],
        "pnl": [50.0, 50.0, -30.0, 20.0],
    })
    blocks = build_daily_blocks(df, initial_capital=1000.0)

    t.eq(blocks.n_days, 3, "3 distinct trading days")
    t.eq(blocks.n_trades, 4, "4 trade rows total")
    t.check(list(blocks.day_gap) == [1, 4, 56], f"day_gap == [1, 4, 56], got {list(blocks.day_gap)}")
    t.near(float(blocks.day_net[0]), 100.0 / 1000.0, 1e-12, "day 1 net pnl (50+50)/1000")
    t.near(float(blocks.day_net[1]), -30.0 / 1000.0, 1e-12, "day 2 net pnl -30/1000")


def run_build_daily_blocks_windowed_gap_check(t: Suite) -> None:
    """Rolling-validation combined files stitch independent windows together
    -- window boundaries must never be read as a real trading gap, and two
    windows overlapping on the same real calendar date must become two
    SEPARATE blocks, not merged into one (see ftmo_simulator.py module
    docstring point 6 and build_daily_blocks' own docstring).

    Window 0: 2024-01-01 (two trades, net pnl 20) -> 2024-01-05 (pnl -5);
      a real 4-day gap WITHIN the window.
    Window 1: 2020-06-01 (net pnl 0) -> 2020-06-04 (pnl 7); a real 3-day gap
      WITHIN the window -- chronologically BEFORE window 0's dates, proving
      grouping is by window then date, not a global chronological re-sort.
    Window 2: 2024-01-01 (pnl 999) -- the EXACT same calendar date as
      window 0's first day, but a different window -- must become its own
      5th block, not get summed into window 0's 20."""
    df = pd.DataFrame({
        "window_id": [0, 0, 0, 1, 1, 1, 2],
        "date": ["2024-01-01", "2024-01-01", "2024-01-05", "2020-06-01", "2020-06-01", "2020-06-04", "2024-01-01"],
        "pnl": [10.0, 10.0, -5.0, 100.0, -100.0, 7.0, 999.0],
    })
    blocks = build_daily_blocks(df, initial_capital=1000.0, window_id_col="window_id")

    t.eq(blocks.n_days, 5, "5 separate day-blocks: overlapping window 2 is NOT merged into window 0's same date")
    t.eq(blocks.n_trades, 7, "7 trade rows total")
    t.check(
        list(blocks.day_gap) == [1, 4, 1, 3, 1],
        f"day_gap == [1, 4, 1, 3, 1] -- got {list(blocks.day_gap)} "
        "(gap=1 forced at every window boundary; the jump from window 0's 2024 dates to window 1's 2020 "
        "dates must NOT produce a huge or negative gap)",
    )
    t.near(float(blocks.day_net[0]), 20.0 / 1000.0, 1e-12, "window 0's first day: net (10+10)/1000")
    t.near(float(blocks.day_net[4]), 999.0 / 1000.0, 1e-12,
           "window 2's block on the SAME calendar date as window 0's first day stays independent (999/1000, not (20+999)/1000)")


def run_funded_payout_sweep_check(t: Suite) -> None:
    # +10%/day, 2-day cycles, 2 cycles, 50% split, no loss-limit reachable.
    # Cycle 1: 1000 -> 1100 -> 1210, profit 210, payout 105, reset to 1000.
    # Cycle 2: identical (baseline is always the original account_size, since
    # a payout always resets balance exactly back to it) -> payout 105 again.
    blocks = _blocks(day_net=[0.10], day_worst=[0.0])
    rules = FundedRules(
        max_daily_loss_pct=100.0, max_total_loss_pct=100.0, profit_split_pct=50.0,
        payout_interval_trading_days=2, max_payout_cycles=2,
    )
    rng = np.random.default_rng(0)

    res = simulate_funded_payouts(blocks, rng, n_accounts=1, account_size=1000.0, rules=rules,
                                   max_inactivity_calendar_days=9999)

    t.near(float(res.total_payout_usd[0]), 210.0, 1e-9, "two identical cycles each pay 50% of 210 profit = 105 -> 210 total")
    t.near(float(res.final_balance_usd[0]), 1000.0, 1e-9, "balance resets to the original account_size after each payout")
    t.eq(int(res.cycles_survived[0]), 2, "both cycles completed")
    t.check(not bool(res.breached[0]), "no breach when loss limits are unreachable")


def run_payout_over_time_check(t: Suite) -> None:
    """Verifies payout_by_cycle recording and the cumulative-payout-by-month
    conversion behind the "average payout after N months" chart the user
    asked for. Same +10%/day/50% split as run_funded_payout_sweep_check,
    extended to 6 cycles (each pays an identical 105, since balance always
    resets exactly to baseline) so month-horizon selection has more than one
    real data point to pick from."""
    blocks = _blocks(day_net=[0.10], day_worst=[0.0])
    rules = FundedRules(max_daily_loss_pct=100.0, max_total_loss_pct=100.0, profit_split_pct=50.0,
                         payout_interval_trading_days=2, max_payout_cycles=6, payout_interval_calendar_days=14.0)
    rng = np.random.default_rng(0)

    res = simulate_funded_payouts(blocks, rng, n_accounts=1, account_size=1000.0, rules=rules,
                                   max_inactivity_calendar_days=9999, record_payout_history=True)

    t.check(res.payout_by_cycle is not None, "payout_by_cycle recorded when record_payout_history=True")
    t.check(
        bool(np.allclose(res.payout_by_cycle[0], [105.0] * 6)),
        f"every cycle pays the identical 105 -- got {res.payout_by_cycle[0].tolist()}",
    )

    class _CfgStub:  # duck-typed stand-in: _cumulative_payout_horizons only reads cfg.funded
        funded = rules

    months_elapsed, cumulative, horizons = _cumulative_payout_horizons(res, _CfgStub())

    t.near(float(months_elapsed[0]), 14.0 / 30.0, 1e-9, "cycle 1 lands at 14/30 months (14-day cycle, 30-day month)")
    t.near(float(cumulative[0, -1]), 630.0, 1e-9, "cumulative after all 6 cycles = 6*105")
    t.near(horizons[1], 210.0, 1e-9, "1-month horizon snaps to the nearest real cycle (cycle 2, 0.93mo) -> cumulative 210")
    t.near(horizons[12], 630.0, 1e-9, "12-month horizon, with no cycle that far out, falls back to the last real cycle (630)")


def run_funded_payout_loss_breach_check(t: Suite) -> None:
    # A single day that instantly blows the static total-loss floor.
    blocks = _blocks(day_net=[-0.50], day_worst=[-0.50])
    rules = FundedRules(
        max_daily_loss_pct=100.0, max_total_loss_pct=10.0, profit_split_pct=50.0,
        payout_interval_trading_days=5, max_payout_cycles=3,
    )
    rng = np.random.default_rng(0)

    res = simulate_funded_payouts(blocks, rng, n_accounts=1, account_size=1000.0, rules=rules,
                                   max_inactivity_calendar_days=9999)

    t.check(bool(res.breached[0]), "50% single-day loss breaches a 10% static total-loss floor")
    t.eq(int(res.breach_reason[0]), BREACH_LOSS_LIMIT, "breach classified as a loss-limit breach")
    t.eq(int(res.cycles_survived[0]), 0, "breached inside cycle 1, so 0 completed cycles")
    t.near(float(res.total_payout_usd[0]), 0.0, 1e-9, "no payout ever paid before the breach")


def run_funded_payout_inactivity_breach_check(t: Suite) -> None:
    # A perfectly fine pnl day, but with a real calendar gap past the limit.
    blocks = _blocks(day_net=[0.01], day_worst=[0.0], day_gap=[75])
    rules = FundedRules(
        max_daily_loss_pct=5.0, max_total_loss_pct=10.0, profit_split_pct=50.0,
        payout_interval_trading_days=5, max_payout_cycles=3,
    )
    rng = np.random.default_rng(0)

    res = simulate_funded_payouts(blocks, rng, n_accounts=1, account_size=1000.0, rules=rules,
                                   max_inactivity_calendar_days=60)

    t.check(bool(res.breached[0]), "a 75-day gap breaches a 60-day inactivity limit even with a winning day's pnl")
    t.eq(int(res.breach_reason[0]), BREACH_INACTIVITY, "breach classified as inactivity, not a loss-limit breach")


def run_funnel_retry_and_give_up_check(t: Suite) -> None:
    """Exercises simulate_funnel's actual control flow, not just the single-
    stage arithmetic the earlier checks cover: Stage 1 always passes
    immediately (a huge, single up-day pool, target trivially cleared on day
    1), but Stage 2 can NEVER pass (max_days_per_attempt=1, so even this
    same explosive up-day can't reach Stage 2's target in the one day it's
    allowed) -- every cycle must therefore end in a fresh Stage 1 re-attempt,
    exactly the "failing Verification restarts the Challenge" assumption
    documented in simulate_funnel's docstring. After exhausting
    max_challenge_attempts, every trader must show: reached Stage 2 at least
    once, never funded, gave up, and used EXACTLY max_challenge_attempts
    Stage 1 purchases (not one more, not one fewer)."""
    blocks = _blocks(day_net=[0.50], day_worst=[0.0])  # always clears any sane Stage 1 target instantly
    stage1 = StageRules(profit_target_pct=10.0, max_daily_loss_pct=100.0, max_total_loss_pct=100.0, min_trading_days=1)
    stage2 = StageRules(profit_target_pct=1000.0, max_daily_loss_pct=100.0, max_total_loss_pct=100.0, min_trading_days=1)
    funded = FundedRules(max_daily_loss_pct=5.0, max_total_loss_pct=10.0, profit_split_pct=80.0,
                          payout_interval_trading_days=10, max_payout_cycles=1)
    cfg = FtmoConfig(
        account_sizes=[10000.0], n_sims=5, seed=0, max_days_per_attempt=1,  # 1 day: Stage 2's 1000% target is unreachable
        max_challenge_attempts=3, max_inactivity_calendar_days=9999,
        stage1=stage1, stage2=stage2, funded=funded,
    )
    rng = np.random.default_rng(0)  # irrelevant: only 1 possible day exists, every draw is forced

    n_traders = 5
    res = simulate_funnel(blocks, rng, n_traders, cfg)

    t.check(bool(res.ever_reached_stage2.all()), "every trader passes the trivial Stage 1 at least once")
    t.check(not res.funded.any(), "nobody ever gets funded -- Stage 2's target is unreachable by construction")
    t.check(bool(res.gave_up.all()), "every trader gives up once max_challenge_attempts is exhausted")
    t.check((res.challenge_attempts == cfg.max_challenge_attempts).all(),
            f"every trader used exactly {cfg.max_challenge_attempts} Stage 1 purchases, got {res.challenge_attempts.tolist()}")
    t.eq(int(res.stage_attempts_total), n_traders * cfg.max_challenge_attempts * 2,
         "total attempts run = traders x cycles x 2 (one Stage 1 + one Stage 2 every cycle, since Stage 1 always passes)")


def run_funded_no_payout_on_losing_cycle_check(t: Suite) -> None:
    """A losing cycle must pay nothing AND must not reset balance toward the
    baseline (only a PROFITABLE cycle sweeps/resets) -- and the baseline used
    for the NEXT cycle's profit must still be the ORIGINAL account size, not
    whatever the account fell to, so a later profitable cycle isn't shortchanged
    by an interim dip. Two 2-day cycles, hand-computed:
      Cycle 1 (down day -2% twice): 1000 -> 980 -> 960.4. Below baseline
        (1000) -> has_profit False -> pays $0, balance stays 960.4 (NOT reset).
      Cycle 2 (up day +10% twice): 960.4 -> 1056.44 -> 1162.084. Profit is
        measured against the ORIGINAL baseline (1000, unchanged by cycle 1's
        loss), so profit = 162.084 -> payout = 50% * 162.084 = 81.042,
        balance resets to 1000."""
    blocks = _blocks(day_net=[-0.02, 0.10], day_worst=[-0.02, 0.0])
    rules = FundedRules(max_daily_loss_pct=100.0, max_total_loss_pct=100.0, profit_split_pct=50.0,
                         payout_interval_trading_days=2, max_payout_cycles=2)
    rng = ScriptedRNG([0, 0, 1, 1])  # cycle 1: down,down (index 0 twice) -- cycle 2: up,up (index 1 twice)

    res = simulate_funded_payouts(blocks, rng, n_accounts=1, account_size=1000.0, rules=rules,
                                   max_inactivity_calendar_days=9999)

    t.check(not bool(res.breached[0]), "neither cycle breaches (loss limits are wide open)")
    t.eq(int(res.cycles_survived[0]), 2, "both cycles completed")
    t.near(float(res.total_payout_usd[0]), 81.042, 1e-6,
           "only cycle 2 pays out, and its profit is measured from the ORIGINAL 1000 baseline (81.042), "
           "not from cycle 1's dip -- would be wrong (e.g. ~100.9) if the losing cycle had incorrectly moved the baseline")
    t.near(float(res.final_balance_usd[0]), 1000.0, 1e-9, "cycle 2 was profitable, so balance resets back to baseline")


def main() -> int:
    failures = 0
    t = Suite("ftmo_simulator")
    run_daily_loss_is_fixed_dollar_check(t)
    run_total_loss_is_static_check(t)
    run_pass_requires_min_trading_days_check(t)
    run_inactivity_breach_check(t)
    run_build_daily_blocks_gap_check(t)
    run_build_daily_blocks_windowed_gap_check(t)
    run_funded_payout_sweep_check(t)
    run_payout_over_time_check(t)
    run_funded_payout_loss_breach_check(t)
    run_funded_payout_inactivity_breach_check(t)
    run_funnel_retry_and_give_up_check(t)
    run_funded_no_payout_on_losing_cycle_check(t)
    failures += t.finish()

    if failures == 0:
        print("\nAll checks passed.")
    else:
        print(f"\n{failures} check(s) FAILED.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
