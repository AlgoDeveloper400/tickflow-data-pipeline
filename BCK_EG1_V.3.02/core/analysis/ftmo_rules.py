"""FTMO Challenge/Verification/Funded rule parameters, read from config.json's
"ftmo" section (added 2026-09-24 by design). Pure data --
no simulation logic here, see ftmo_simulator.py for that.

Rule set used (the user picked "current standard 2-step FTMO Challenge" from
the documented options, later confirmed against FTMO's own site -- see
ftmo_simulator.py's module docstring for the exact source quote): Stage 1
(Challenge) 10% profit target, Stage 2 (Verification) 5% profit target, both
stages 5% max daily loss / 10% max total loss / minimum 4 trading days, no
hard time limit. Max daily loss is a FIXED DOLLAR amount (5% of the account's
ORIGINAL balance, not of the current day's balance) subtracted from that
day's own start balance; max total loss is a separate, always-STATIC 10% of
the account's original balance. Funded stage:
same 5%/10% loss limits, no profit target, 80/20 profit split paid out every
~14 calendar days (approximated as ~10 trading days here since the days this
module resamples are already real weekdays -- see ftmo_simulator.py).
"""

from __future__ import annotations

from dataclasses import dataclass

from core.config.config_loader import get_ftmo_params


@dataclass(frozen=True)
class StageRules:
    profit_target_pct: float
    max_daily_loss_pct: float
    max_total_loss_pct: float
    min_trading_days: int


@dataclass(frozen=True)
class FundedRules:
    max_daily_loss_pct: float
    max_total_loss_pct: float
    profit_split_pct: float
    payout_interval_trading_days: int
    max_payout_cycles: int
    # The config's own calendar-day number, kept alongside the trading-day
    # conversion above -- only used for reporting (e.g. converting cycles to
    # elapsed months). Defaults to FTMO's real 14-day cadence so existing
    # call sites (incl. tests) that don't care about this reporting detail
    # don't need updating.
    payout_interval_calendar_days: float = 14.0


@dataclass(frozen=True)
class FtmoConfig:
    account_sizes: list[float]
    n_sims: int
    seed: int | None
    max_days_per_attempt: int
    max_challenge_attempts: int
    max_inactivity_calendar_days: int
    stage1: StageRules
    stage2: StageRules
    funded: FundedRules


def _stage_rules(d: dict, defaults: dict) -> StageRules:
    return StageRules(
        profit_target_pct=float(d.get("profit_target_pct", defaults["profit_target_pct"])),
        max_daily_loss_pct=float(d.get("max_daily_loss_pct", defaults["max_daily_loss_pct"])),
        max_total_loss_pct=float(d.get("max_total_loss_pct", defaults["max_total_loss_pct"])),
        min_trading_days=int(d.get("min_trading_days", defaults["min_trading_days"])),
    )


def load_ftmo_config() -> FtmoConfig:
    raw = get_ftmo_params()

    account_sizes_raw = raw.get("account_sizes") or [10000, 25000, 100000, 200000]
    account_sizes = [float(x) for x in account_sizes_raw]

    n_sims_raw = raw.get("n_sims", 2000)
    try:
        n_sims = max(1, int(n_sims_raw))
    except (TypeError, ValueError):
        n_sims = 2000

    seed_raw = raw.get("seed")
    seed = None
    if seed_raw is not None and not (isinstance(seed_raw, str) and not seed_raw.strip()):
        try:
            seed = int(seed_raw)
        except (TypeError, ValueError):
            seed = None

    max_days_per_attempt = int(raw.get("max_days_per_attempt", 180))
    max_challenge_attempts = int(raw.get("max_challenge_attempts", 20))
    max_inactivity_calendar_days = int(raw.get("max_inactivity_calendar_days", 60))

    stage1 = _stage_rules(
        raw.get("stage1", {}),
        {"profit_target_pct": 10.0, "max_daily_loss_pct": 5.0, "max_total_loss_pct": 10.0, "min_trading_days": 4},
    )
    stage2 = _stage_rules(
        raw.get("stage2", {}),
        {"profit_target_pct": 5.0, "max_daily_loss_pct": 5.0, "max_total_loss_pct": 10.0, "min_trading_days": 4},
    )

    funded_raw = raw.get("funded", {})
    payout_interval_calendar_days = float(funded_raw.get("payout_interval_calendar_days", 14.0))
    # Real weekday trading days per calendar day ~= 5/7 -- the day-blocks this
    # module resamples are already real historical trading days (weekends
    # never appear), so a 14 calendar-day payout cycle is approximated as
    # ~10 of those trading-day draws. Rounded, minimum 1.
    payout_interval_trading_days = max(1, round(payout_interval_calendar_days * 5.0 / 7.0))
    funded = FundedRules(
        max_daily_loss_pct=float(funded_raw.get("max_daily_loss_pct", 5.0)),
        max_total_loss_pct=float(funded_raw.get("max_total_loss_pct", 10.0)),
        profit_split_pct=float(funded_raw.get("profit_split_pct", 80.0)),
        payout_interval_trading_days=payout_interval_trading_days,
        payout_interval_calendar_days=payout_interval_calendar_days,
        max_payout_cycles=int(funded_raw.get("max_payout_cycles", 26)),
    )

    return FtmoConfig(
        account_sizes=account_sizes,
        n_sims=n_sims,
        seed=seed,
        max_days_per_attempt=max_days_per_attempt,
        max_challenge_attempts=max_challenge_attempts,
        max_inactivity_calendar_days=max_inactivity_calendar_days,
        stage1=stage1,
        stage2=stage2,
        funded=funded,
    )
