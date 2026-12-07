"""FTMO Challenge / Verification / Funded-payout Monte Carlo simulator.

Answers "would this strategy pass an FTMO Challenge, and how many payouts
would a funded account theoretically get?" from a completed MULTI-SYMBOL
portfolio backtest's real trades.csv -- no re-simulation of the strategy
itself, this is a post-hoc resampling analysis exactly like
core/analysis/monte_carlo.py, with FTMO's stage/daily-loss/total-loss/payout
rules laid on top.

METHOD (every design choice below is a deliberate modeling assumption, not a
guess -- stated here so it's never silently baked in):

1. Real per-trade dollar pnl is converted to a % of the REAL backtest's own
   initial_capital. That % is then assumed to be what the same strategy would
   risk per trade at ANY of the four FTMO account sizes -- i.e. position
   sizing is assumed to scale proportionally with account size, preserving
   the same % risk per trade the real backtest actually took (including
   whatever lot_scaling.enabled already did in that real run). This engine
   does NOT re-simulate the strategy at each account size; re-deriving lot
   sizes/fills for four hypothetical account sizes would mean re-running the
   whole backtest four times, out of scope for a post-hoc analysis script.

2. Trades are grouped into real calendar trading days (the "date" column).
   For each real historical day this reduces to exactly two numbers:
     day_net_pct   = that day's total pnl / initial_capital (the day's close-
                     to-close return)
     day_worst_pct = the worst RUNNING drawdown reached at any point during
                     that day, relative to the day's start (<= 0, and
                     <= day_net_pct) -- reconstructed from the real
                     intraday trade sequence, so a day that dipped hard mid-
                     session and partly recovered is NOT mistaken for a mild
                     day just because it closed flat.
   Simulated days are then a Monte Carlo BLOCK bootstrap: each simulated
   trading day = one real historical day drawn at random, WITH replacement,
   applying both of its two numbers together (so a real day's intraday shape
   is never split apart). This lets real tail-risk days (e.g. the CPI/Fed
   spread-widening events already confirmed in this account's tick data)
   reappear in the simulated distribution exactly as violent as they really
   were, unlike a naive per-trade shuffle.

3. Daily loss floor = that simulated day's own start-of-day balance MINUS a
   FIXED DOLLAR amount (max_daily_loss_pct of the account's ORIGINAL starting
   balance -- never recalculated off the current, possibly larger, balance).
   Total loss floor = a separate, always-static max_total_loss_pct of the
   account's ORIGINAL starting balance. Both checked at the day's worst
   point, not just its close. Confirmed against FTMO's own Academy wording
   (academy.ftmo.com/lesson/maximum-daily-loss): "Account balance at
   midnight of the previous day - 5% of the Initial Simulated Capital" --
   i.e. a fixed-dollar daily allowance, NOT a percentage of the current day's
   balance. This matters here: as a compounding account grows, a fixed-
   dollar daily cushion is a shrinking percentage of the (larger) current
   balance, so the daily rule gets relatively easier to trip the more the
   account has grown -- captured correctly by this simulator, and worth
   knowing when reading the funded-stage results below.

4. Since every FTMO rule here is a PERCENTAGE of the starting balance, and
   dollar starting balance cancels out of every ratio, Stage 1/Stage 2 pass
   rates and attempts-to-pass are mathematically IDENTICAL at every account
   size -- confirmed by construction, not assumed. Simulate stage
   pass/fail ONCE (in percentage terms), then apply the four account sizes
   only where dollars actually matter: the funded payout stage.

5. Inactivity rule: FTMO closes an account after 60 CONSECUTIVE calendar
   days with zero trades (a warning fires at 30 days; nothing happens until
   60 -- confirmed against FTMO's own site). Each real historical trading day
   also carries the calendar-day GAP since the previous real trading day, so
   a simulated day drawn with a gap >= max_inactivity_calendar_days is an
   inactivity breach, distinct from a loss-limit breach. This matters for a
   low-frequency strategy (long real gaps between trades) in a way a plain
   trading-day bootstrap (which only ever "sees" days that had a trade, and
   so can never reproduce a long real silence) would silently miss.

6. Rolling-validation source (added 2026-09-24): this simulator can also
   bootstrap from the multi-symbol ROLLING VALIDATION combined files
   (multiple independent walk-forward windows' real trades stitched
   together) instead of just the single standard-backtest split -- a
   stronger basis, since each window's out-of-sample trades were never used
   to tune anything for that window. The stitched file's window BOUNDARIES
   are not real time, though: window 3 might start trading in 2024 right
   after window 2's slice ends in 2021, so a plain calendar-gap calculation
   across the whole file would read that seam as a multi-year inactivity
   breach that never happened. build_daily_blocks' window_id_col handles
   this -- see its own docstring.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.analysis.ftmo_rules import FtmoConfig, FundedRules, StageRules


@dataclass
class DayBlocks:
    day_net: np.ndarray  # (D,) day close-to-close return, fraction of initial_capital
    day_worst: np.ndarray  # (D,) worst intraday running return that day, <= 0 and <= day_net
    day_gap: np.ndarray  # (D,) int, calendar days since the PREVIOUS real trading day (see point 5 below)
    n_days: int
    n_trades: int


def build_daily_blocks(
    trades_df: pd.DataFrame, initial_capital: float, window_id_col: str | None = None
) -> DayBlocks:
    """Groups a portfolio trades.csv (already in true execution order -- see
    module docstring point 2) into per-day (net, worst-intraday, calendar-gap)
    triples, sorted chronologically (ISO 'YYYY-MM-DD' date strings sort the
    same as their dates, so a plain groupby(sort=True) is enough -- no manual
    datetime sort needed). Row order within a date group is preserved (pandas
    groupby default), which is what makes the intraday worst-point
    reconstruction meaningful.

    window_id_col: pass the name of a window-id column (e.g. "window_id") when
    trades_df is a rolling-validation COMBINED file spanning several
    independent windows stitched together -- see module docstring point 6.
    Without this, a stitched file's window seams (which can be hundreds of
    calendar days, purely a folder-structure artifact, not a real trading
    gap) would corrupt every day_gap value at and after that seam. With it:
      - grouping is by (window_id, date), not just date, since ROLLING
        windows can legitimately overlap in calendar time (shift_enabled),
        so the same real date can appear in two different windows with two
        different pnl outcomes -- each becomes its own independent block,
        not merged into one (merging would silently double up that day's
        risk into a single number instead of two separate historical
        observations).
      - day_gap is only ever computed between two consecutive entries that
        share the SAME window_id; the first day of every window (including
        the very first) is treated as gap=1, exactly like the dataset's
        true first day -- a window boundary is never mistaken for a real
        multi-month trading silence.
    """
    if initial_capital == 0:
        raise ValueError("initial_capital must be non-zero")

    windowed = window_id_col is not None and window_id_col in trades_df.columns
    # A single-column groupby key must be passed as a plain string, not a
    # 1-element list, or pandas wraps every key in a 1-tuple instead of
    # giving back the plain date string.
    group_keys = [window_id_col, "date"] if windowed else "date"

    day_net_list: list[float] = []
    day_worst_list: list[float] = []
    keys: list = []
    for key, group in trades_df.groupby(group_keys, sort=True):
        pct = group["pnl"].to_numpy(dtype=np.float64) / initial_capital
        cum = np.cumsum(pct)
        day_worst_list.append(min(0.0, float(cum.min())))
        day_net_list.append(float(cum[-1]))
        keys.append(key)

    n = len(keys)
    day_gap = np.ones(n, dtype=np.int64)
    if n > 1:
        if windowed:
            window_ids = np.asarray([k[0] for k in keys])
            dates = pd.to_datetime(pd.Series([k[1] for k in keys]))
            diffs = dates.diff().dt.days.to_numpy()
            same_window = window_ids[1:] == window_ids[:-1]
            idx = np.arange(1, n)[same_window]
            day_gap[idx] = diffs[idx].astype(np.int64)
        else:
            # Calendar days since the PREVIOUS real trading day, one value per
            # day -- see module docstring point 5. The very first real
            # trading day has no predecessor in this data; treated as a
            # same-day gap of 1 (negligible, since it's a single historical
            # day out of however many are in the pool and never itself
            # triggers an inactivity breach).
            dates = pd.to_datetime(pd.Series(keys))
            day_gap[1:] = dates.diff().dt.days.to_numpy()[1:]

    return DayBlocks(
        day_net=np.asarray(day_net_list, dtype=np.float64),
        day_worst=np.asarray(day_worst_list, dtype=np.float64),
        day_gap=day_gap,
        n_days=n,
        n_trades=len(trades_df),
    )


# Outcome codes for a single stage attempt.
OUTCOME_IN_PROGRESS = 0
OUTCOME_PASSED = 1
OUTCOME_BREACHED = 2
OUTCOME_TIMED_OUT = 3
OUTCOME_INACTIVITY = 4

# FTMO's own rule (confirmed against ftmo.com): a warning fires at 30
# consecutive calendar days with no trade, and the account is closed after a
# further 30 (60 total) -- see module docstring point 5.
DEFAULT_MAX_INACTIVITY_CALENDAR_DAYS = 60


@dataclass
class StageAttemptResult:
    outcome: np.ndarray  # (n,) int8, one of the OUTCOME_* codes above
    days_taken: np.ndarray  # (n,) int, trading days used in this attempt
    final_return_pct: np.ndarray  # (n,) float, (final_balance - start) / start
    # Only with record_drawdown=True (fractions of the starting balance unless noted). Every value is
    # taken at the day's WORST point, so a breaching day is included at its full depth:
    max_dd_from_start: np.ndarray | None = None  # deepest dip below the starting balance (the 10% total-loss floor is measured from here)
    max_dd_peak: np.ndarray | None = None  # deepest peak-to-trough, fraction of the running peak (peaks = closed-day highs)
    max_day_loss: np.ndarray | None = None  # worst single-day drop from that day's start (the 5% daily limit is measured this way)


def simulate_stage_attempts(
    blocks: DayBlocks,
    rng: np.random.Generator,
    n_attempts: int,
    rules: StageRules,
    max_days: int,
    max_inactivity_calendar_days: int = DEFAULT_MAX_INACTIVITY_CALENDAR_DAYS,
    record_drawdown: bool = False,
) -> StageAttemptResult:
    """Runs n_attempts independent, percentage-based stage attempts in
    parallel (vectorized over attempts, one Python step per simulated day).
    Start balance is always 1.0 -- see module docstring point 4 for why this
    is exact, not an approximation, across every FTMO account size.

    Daily loss floor matches FTMO's real rule exactly, confirmed against
    FTMO's own Academy lesson (academy.ftmo.com/lesson/maximum-daily-loss):
    "Account balance at midnight of the previous day - 5% of the Initial
    Simulated Capital" -- a FIXED DOLLAR daily allowance (5% of the ORIGINAL
    starting balance, never recalculated off the current day's balance),
    subtracted from that day's own start balance. This is NOT the same as
    "5% of today's balance" -- as the account compounds, a fixed-dollar
    cushion is an ever-SMALLER percentage of the (larger) current balance,
    making the daily rule relatively easier to trip the more the account has
    grown. Total loss stays a separate, always-static 10%-of-initial floor.

    Inactivity: a simulated day drawn with a real calendar gap (since the
    previous real trading day) >= max_inactivity_calendar_days ends the
    attempt as OUTCOME_INACTIVITY, distinct from a loss-limit breach -- see
    module docstring point 5."""
    start_balance = 1.0
    balance = np.full(n_attempts, start_balance, dtype=np.float64)
    trading_days = np.zeros(n_attempts, dtype=np.int64)
    outcome = np.full(n_attempts, OUTCOME_IN_PROGRESS, dtype=np.int8)
    days_taken = np.zeros(n_attempts, dtype=np.int64)
    if record_drawdown:
        peak = np.full(n_attempts, start_balance, dtype=np.float64)
        max_dd_from_start = np.zeros(n_attempts, dtype=np.float64)
        max_dd_peak = np.zeros(n_attempts, dtype=np.float64)
        max_day_loss = np.zeros(n_attempts, dtype=np.float64)

    daily_loss_amount = start_balance * (rules.max_daily_loss_pct / 100.0)  # fixed $ amount, of INITIAL balance
    total_floor = start_balance * (1.0 - rules.max_total_loss_pct / 100.0)
    target_balance = start_balance * (1.0 + rules.profit_target_pct / 100.0)

    active = np.arange(n_attempts)
    for day in range(1, max_days + 1):
        if active.size == 0:
            break

        draws = rng.integers(0, blocks.n_days, size=active.size)
        net = blocks.day_net[draws]
        worst = blocks.day_worst[draws]
        gap = blocks.day_gap[draws]

        day_start = balance[active]
        worst_point = day_start * (1.0 + worst)
        day_end = day_start * (1.0 + net)

        if record_drawdown:
            max_dd_from_start[active] = np.maximum(max_dd_from_start[active], np.maximum(0.0, start_balance - worst_point) / start_balance)
            max_dd_peak[active] = np.maximum(max_dd_peak[active], np.maximum(0.0, peak[active] - worst_point) / peak[active])
            max_day_loss[active] = np.maximum(max_day_loss[active], np.maximum(0.0, day_start - worst_point) / start_balance)
            peak[active] = np.maximum(peak[active], day_end)

        inactive = gap >= max_inactivity_calendar_days
        loss_breached = (worst_point <= day_start - daily_loss_amount) | (worst_point <= total_floor)
        breached = inactive | loss_breached

        trading_days[active] += 1
        balance[active] = np.where(breached, worst_point, day_end)
        days_taken[active] = day

        outcome[active[inactive]] = OUTCOME_INACTIVITY
        outcome[active[loss_breached & ~inactive]] = OUTCOME_BREACHED

        survived_local = np.nonzero(~breached)[0]
        survived_global = active[survived_local]
        passed = (balance[survived_global] >= target_balance) & (trading_days[survived_global] >= rules.min_trading_days)
        passed_global = survived_global[passed]
        outcome[passed_global] = OUTCOME_PASSED

        active = survived_global[~passed]

    outcome[active] = OUTCOME_TIMED_OUT  # still trading, target not yet hit, after max_days

    return StageAttemptResult(
        outcome=outcome, days_taken=days_taken, final_return_pct=(balance - start_balance) / start_balance,
        max_dd_from_start=max_dd_from_start if record_drawdown else None,
        max_dd_peak=max_dd_peak if record_drawdown else None,
        max_day_loss=max_day_loss if record_drawdown else None,
    )


@dataclass
class StageDrawdowns:
    """Every Stage 1 (or Stage 2) attempt the funnel ran, with how deep the account went in each."""
    outcome: np.ndarray
    days_taken: np.ndarray
    max_dd_from_start: np.ndarray
    max_dd_peak: np.ndarray
    max_day_loss: np.ndarray


def _stack_stage_attempts(parts: list[StageAttemptResult]) -> StageDrawdowns | None:
    if not parts:
        return None
    return StageDrawdowns(
        outcome=np.concatenate([p.outcome for p in parts]),
        days_taken=np.concatenate([p.days_taken for p in parts]),
        max_dd_from_start=np.concatenate([p.max_dd_from_start for p in parts]),
        max_dd_peak=np.concatenate([p.max_dd_peak for p in parts]),
        max_day_loss=np.concatenate([p.max_day_loss for p in parts]),
    )


@dataclass
class FunnelResult:
    n_traders: int
    funded: np.ndarray  # (n,) bool -- passed both stages within max_challenge_attempts
    gave_up: np.ndarray  # (n,) bool -- never funded within max_challenge_attempts
    challenge_attempts: np.ndarray  # (n,) int -- Stage 1 purchases used (meaningful where funded or gave_up)
    ever_reached_stage2: np.ndarray  # (n,) bool -- passed Stage 1 at least once
    stage_attempts_total: int = 0  # every Stage 1 + Stage 2 attempt run, across every cycle
    stage_attempts_inactivity: int = 0  # ...of which ended OUTCOME_INACTIVITY (diagnostic, not a pass/fail input)
    stage1_dd: StageDrawdowns | None = None  # only with record_drawdown=True: every Stage 1 attempt's depth
    stage2_dd: StageDrawdowns | None = None  # ...and every Stage 2 attempt's


def simulate_funnel(
    blocks: DayBlocks, rng: np.random.Generator, n_traders: int, cfg: FtmoConfig, record_drawdown: bool = False
) -> FunnelResult:
    """One simulated 'trader' keeps re-buying the Challenge (fresh Stage 1
    attempt) until they pass Stage 1 AND then Stage 2, or exhaust
    max_challenge_attempts. Failing Stage 2 sends them back to a fresh
    Stage 1 attempt (the conservative, real-world assumption -- a failed
    Verification is not assumed to be retried for free)."""
    remaining = np.arange(n_traders)
    challenge_attempts = np.zeros(n_traders, dtype=np.int64)
    ever_reached_stage2 = np.zeros(n_traders, dtype=bool)
    funded = np.zeros(n_traders, dtype=bool)
    stage_attempts_total = 0
    stage_attempts_inactivity = 0
    s1_parts: list[StageAttemptResult] = []
    s2_parts: list[StageAttemptResult] = []

    cycle = 0
    while remaining.size > 0 and cycle < cfg.max_challenge_attempts:
        cycle += 1
        s1 = simulate_stage_attempts(
            blocks, rng, remaining.size, cfg.stage1, cfg.max_days_per_attempt, cfg.max_inactivity_calendar_days,
            record_drawdown=record_drawdown,
        )
        if record_drawdown:
            s1_parts.append(s1)
        challenge_attempts[remaining] += 1
        stage_attempts_total += s1.outcome.size
        stage_attempts_inactivity += int((s1.outcome == OUTCOME_INACTIVITY).sum())

        s1_pass_local = np.nonzero(s1.outcome == OUTCOME_PASSED)[0]
        s1_pass_global = remaining[s1_pass_local]
        ever_reached_stage2[s1_pass_global] = True

        newly_funded_global = np.empty(0, dtype=np.int64)
        if s1_pass_global.size > 0:
            s2 = simulate_stage_attempts(
                blocks, rng, s1_pass_global.size, cfg.stage2, cfg.max_days_per_attempt, cfg.max_inactivity_calendar_days,
                record_drawdown=record_drawdown,
            )
            if record_drawdown:
                s2_parts.append(s2)
            stage_attempts_total += s2.outcome.size
            stage_attempts_inactivity += int((s2.outcome == OUTCOME_INACTIVITY).sum())
            s2_pass_local = np.nonzero(s2.outcome == OUTCOME_PASSED)[0]
            newly_funded_global = s1_pass_global[s2_pass_local]
            funded[newly_funded_global] = True

        still_trying = np.setdiff1d(remaining, newly_funded_global, assume_unique=True)
        remaining = still_trying

    gave_up = np.zeros(n_traders, dtype=bool)
    gave_up[remaining] = True

    return FunnelResult(
        n_traders=n_traders,
        funded=funded,
        gave_up=gave_up,
        challenge_attempts=challenge_attempts,
        ever_reached_stage2=ever_reached_stage2,
        stage_attempts_total=stage_attempts_total,
        stage_attempts_inactivity=stage_attempts_inactivity,
        stage1_dd=_stack_stage_attempts(s1_parts),
        stage2_dd=_stack_stage_attempts(s2_parts),
    )


# breach_reason codes for PayoutResult.
BREACH_NONE = 0
BREACH_LOSS_LIMIT = 1
BREACH_INACTIVITY = 2


@dataclass
class PayoutResult:
    n_accounts: int
    account_size: float
    cycles_survived: np.ndarray  # (n,) int, completed payout cycles before breach or horizon end
    breached: np.ndarray  # (n,) bool -- account blew before reaching max_payout_cycles
    breach_reason: np.ndarray  # (n,) int8, one of the BREACH_* codes above (BREACH_NONE if not breached)
    total_payout_usd: np.ndarray  # (n,) float, sum of every payout received
    final_balance_usd: np.ndarray  # (n,) float
    balance_path: np.ndarray | None = None  # (n, total_days+1), only when record_path=True -- see below
    payout_by_cycle: np.ndarray | None = None  # (n, max_payout_cycles), only when record_payout_history=True
    # Only with record_drawdown=True, all (n, max_payout_cycles): how deep each account went DURING each payout
    # cycle, as fractions (floor/day: of the account size; peak: of the cycle's running peak). cycle_ran marks the
    # cycles an account actually started (a breaching cycle counts, at its full depth); the rest are not data.
    cycle_dd_floor: np.ndarray | None = None
    cycle_dd_peak: np.ndarray | None = None
    cycle_dd_day: np.ndarray | None = None
    cycle_ran: np.ndarray | None = None


def simulate_funded_payouts(
    blocks: DayBlocks,
    rng: np.random.Generator,
    n_accounts: int,
    account_size: float,
    rules: FundedRules,
    max_inactivity_calendar_days: int = DEFAULT_MAX_INACTIVITY_CALENDAR_DAYS,
    record_path: bool = False,
    record_payout_history: bool = False,
    record_drawdown: bool = False,
) -> PayoutResult:
    """Runs n_accounts funded accounts forward in payout-interval cycles.
    Each cycle = payout_interval_trading_days of resampled real days. At the
    end of a cycle, if balance is above the last payout baseline, the ENTIRE
    profit since that baseline is swept out: profit_split_pct of it paid to
    the trader, the rest kept by the firm, and the account balance resets
    DOWN to the baseline for the next cycle (so the static total-loss floor
    stays anchored to the ORIGINAL account size the whole time, matching
    FTMO's real static-total-loss rule). A losing cycle pays nothing and the
    baseline is left unchanged (no clawback). Stops early on a daily/total
    loss breach; otherwise runs for max_payout_cycles cycles.

    Daily loss floor is a FIXED DOLLAR amount (5% of the account's ORIGINAL
    nominal size, same as Stage 1/2 -- see simulate_stage_attempts' docstring
    for the exact FTMO wording this matches), subtracted from that day's own
    start balance -- NOT recalculated off the current balance, and not
    re-based after a payout resets balance toward the baseline.

    record_payout_history=True also returns payout_by_cycle: the exact dollar
    amount paid AT each cycle (0 before the account is funded... there's no
    such thing here, every account starts funded; 0 for a losing/flat cycle;
    0 for every cycle after a breach). Cheap for the full simulated
    population (unlike record_path, which is memory-heavy and only ever
    sampled for a small fan-chart subset) -- this is what
    plot_payout_over_time uses to answer "average payout after N months"
    across every simulated account, breaches included."""
    balance = np.full(n_accounts, account_size, dtype=np.float64)
    baseline = np.full(n_accounts, account_size, dtype=np.float64)
    total_payout = np.zeros(n_accounts, dtype=np.float64)
    cycles_survived = np.zeros(n_accounts, dtype=np.int64)
    breached = np.zeros(n_accounts, dtype=bool)
    breach_reason = np.full(n_accounts, BREACH_NONE, dtype=np.int8)

    daily_loss_amount = account_size * (rules.max_daily_loss_pct / 100.0)  # fixed $ amount, of ORIGINAL size
    total_floor = account_size * (1.0 - rules.max_total_loss_pct / 100.0)

    total_days = rules.max_payout_cycles * rules.payout_interval_trading_days
    path = None
    if record_path:
        path = np.full((n_accounts, total_days + 1), np.nan, dtype=np.float64)
        path[:, 0] = account_size
    day_counter = 0

    payout_by_cycle = np.zeros((n_accounts, rules.max_payout_cycles), dtype=np.float64) if record_payout_history else None
    if record_drawdown:
        shape = (n_accounts, rules.max_payout_cycles)
        cycle_dd_floor = np.zeros(shape, dtype=np.float64)
        cycle_dd_peak = np.zeros(shape, dtype=np.float64)
        cycle_dd_day = np.zeros(shape, dtype=np.float64)
        cycle_ran = np.zeros(shape, dtype=bool)
        peak = np.zeros(n_accounts, dtype=np.float64)

    def _fill_forward_then(day_idx: int) -> None:
        if record_path:
            path[:, day_idx] = path[:, day_idx - 1]

    active = np.arange(n_accounts)
    for cycle in range(1, rules.max_payout_cycles + 1):
        if active.size == 0:
            break

        cycle_breached = np.zeros(active.size, dtype=bool)
        if record_drawdown:
            cycle_ran[active, cycle - 1] = True
            peak[active] = balance[active]  # each payout cycle's peak starts from where the cycle starts
        for _day in range(rules.payout_interval_trading_days):
            day_counter += 1
            _fill_forward_then(day_counter)  # every account, breached-and-done included

            still = np.nonzero(~cycle_breached)[0]
            if still.size == 0:
                continue
            idx_global = active[still]

            draws = rng.integers(0, blocks.n_days, size=still.size)
            net = blocks.day_net[draws]
            worst = blocks.day_worst[draws]
            gap = blocks.day_gap[draws]

            day_start = balance[idx_global]
            worst_point = day_start * (1.0 + worst)
            day_end = day_start * (1.0 + net)

            if record_drawdown:
                c = cycle - 1
                cycle_dd_floor[idx_global, c] = np.maximum(cycle_dd_floor[idx_global, c], np.maximum(0.0, account_size - worst_point) / account_size)
                cycle_dd_peak[idx_global, c] = np.maximum(cycle_dd_peak[idx_global, c], np.maximum(0.0, peak[idx_global] - worst_point) / peak[idx_global])
                cycle_dd_day[idx_global, c] = np.maximum(cycle_dd_day[idx_global, c], np.maximum(0.0, day_start - worst_point) / account_size)
                peak[idx_global] = np.maximum(peak[idx_global], day_end)

            day_inactive = gap >= max_inactivity_calendar_days
            day_loss_breach = (worst_point <= day_start - daily_loss_amount) | (worst_point <= total_floor)
            day_breach = day_inactive | day_loss_breach
            balance[idx_global] = np.where(day_breach, worst_point, day_end)
            cycle_breached[still[day_breach]] = True

            breach_reason[idx_global[day_inactive]] = BREACH_INACTIVITY
            breach_reason[idx_global[day_loss_breach & ~day_inactive]] = BREACH_LOSS_LIMIT

            if record_path:
                path[idx_global, day_counter] = balance[idx_global]

        breached_global = active[cycle_breached]
        breached[breached_global] = True
        cycles_survived[breached_global] = cycle - 1  # this cycle did not complete

        survivors_local = np.nonzero(~cycle_breached)[0]
        survivors_global = active[survivors_local]
        cycles_survived[survivors_global] = cycle

        profit = balance[survivors_global] - baseline[survivors_global]
        has_profit = profit > 0.0
        payout_now = np.where(has_profit, profit * (rules.profit_split_pct / 100.0), 0.0)
        total_payout[survivors_global] += payout_now
        if record_payout_history:
            payout_by_cycle[survivors_global, cycle - 1] = payout_now
        # Sweep the FULL profit out (trader's cut + firm's cut), resetting to
        # baseline; a losing/flat cycle leaves balance and baseline as-is.
        balance[survivors_global] = np.where(has_profit, baseline[survivors_global], balance[survivors_global])
        if record_path:
            # The reset (if any) takes effect visibly at the end of this
            # cycle's last day -- the sawtooth shape of a real payout account.
            path[survivors_global, day_counter] = balance[survivors_global]

        active = survivors_global

    if record_path and day_counter < total_days:
        # Every account resolved (breached or fully paid out) before the
        # horizon's last day -- forward-fill the rest so percentile bands
        # stay flat to the end instead of leaving trailing NaN columns.
        path[:, day_counter + 1 :] = path[:, [day_counter]]

    return PayoutResult(
        n_accounts=n_accounts,
        account_size=account_size,
        cycles_survived=cycles_survived,
        breached=breached,
        breach_reason=breach_reason,
        total_payout_usd=total_payout,
        final_balance_usd=balance,
        balance_path=path,
        payout_by_cycle=payout_by_cycle,
        cycle_dd_floor=cycle_dd_floor if record_drawdown else None,
        cycle_dd_peak=cycle_dd_peak if record_drawdown else None,
        cycle_dd_day=cycle_dd_day if record_drawdown else None,
        cycle_ran=cycle_ran if record_drawdown else None,
    )
