"""FTMO Challenge/Verification/Funded-payout analysis on a completed
PORTFOLIO (shared-account, multi-symbol) backtest. Portfolio-only by design --
FTMO accounts are single shared accounts, so this has no single-symbol
counterpart.

Reads the trades already written by 03_multi_backtest_cli.exe AND (if
present) 04_multi_rolling_validation_cli.exe -- does not re-run any
simulation. See core/analysis/ftmo_simulator.py's module docstring for the
full methodology and every modeling assumption made, including why the
rolling-validation source (module docstring point 6) is a stronger basis
than the plain standard-backtest split when both are available.

Works for whichever strategy is currently active in config.json's
"strategy_name" -- same as scripts/05_multi_monte_carlo.py, nothing
here is specific to one strategy.

Usage:
    python scripts/08_ftmo_stages_and_payouts.py

Also runs the same analysis against the iceberg-mode backtest
("standard_iceberg", if that tree exists -- see scripts/07_iceberg_comparison.py)
alongside the plain baseline, not instead of it. Rolling validation has no
iceberg-mode counterpart (core/rolling/rolling_output.cpp only branches on
coin-flip mode), so that source stays baseline-only.

Results:
    {output_root}/{strategy_name}/FTMO Stages And Payouts/standard/MULTI_BACKTEST/<phase>/
    {output_root}/{strategy_name}/FTMO Stages And Payouts/standard_iceberg/MULTI_BACKTEST/<phase>/
    {output_root}/{strategy_name}/FTMO Stages And Payouts/rolling_validation/MULTI_ROLLING_VALIDATION/<phase>/
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    # Start the worker processes NOW: they import numpy/pandas/matplotlib while this process does the same below
    # (see core/reporting/parallel_charts.py).
    from core.reporting.parallel_charts import warm_up
    warm_up()

import core.reporting.winlong  # noqa: F401 -- patches savefig/to_csv for Windows long paths on import
from core.analysis.ftmo_rules import load_ftmo_config
from core.analysis.ftmo_runner import label_jobs, rolling_jobs
from core.reporting.parallel_charts import Plan, Task, run_plans

LABEL = "MULTI_BACKTEST"


def main() -> None:
    cfg = load_ftmo_config()

    print(f"\n{'=' * 60}\nFTMO Stages And Payouts\n{'=' * 60}")
    print(f"Account sizes: {[f'${s:,.0f}' for s in cfg.account_sizes]}")
    print(
        f"Stage 1: {cfg.stage1.profit_target_pct:.0f}% target, {cfg.stage1.max_daily_loss_pct:.0f}% max daily loss, "
        f"{cfg.stage1.max_total_loss_pct:.0f}% max total loss, min {cfg.stage1.min_trading_days} trading days"
    )
    print(
        f"Stage 2: {cfg.stage2.profit_target_pct:.0f}% target, {cfg.stage2.max_daily_loss_pct:.0f}% max daily loss, "
        f"{cfg.stage2.max_total_loss_pct:.0f}% max total loss, min {cfg.stage2.min_trading_days} trading days"
    )
    print(
        f"Funded: {cfg.funded.profit_split_pct:.0f}% split, cycle every {cfg.funded.payout_interval_trading_days} "
        f"trading days, up to {cfg.funded.max_payout_cycles} cycles"
    )

    # Every phase of every source is independent (each is seeded from the config), so they all run on several CPU
    # cores at once (see core/reporting/parallel_charts.py; BCK_CHART_WORKERS=1 runs them one by one). The headers
    # and "not found" notes are tasks too, so the console reads in exactly the original order.
    def say(text: str) -> Task:
        return Task("builtins", "print", (text,))

    def source(header: str, jobs: list[Task], missing: str) -> Plan:
        return Plan([say(header)] + (jobs if jobs else [say(missing)]))

    plans = [
        source(f"\n--- Source: standard backtest ({LABEL}) ---", label_jobs(LABEL, cfg),
               "No completed standard portfolio backtest found -- run 03_multi_backtest_cli.exe first."),
        source(f"\n--- Source: iceberg backtest ({LABEL}) ---", label_jobs(LABEL, cfg, mode_dir_name="standard_iceberg"),
               "No completed iceberg portfolio backtest found -- run 03_multi_backtest_cli.exe with the active "
               "strategy's enable_iceberg=true first if you want this comparison too (optional; the standard-"
               "backtest analysis above still stands on its own)."),
        source("\n--- Source: rolling validation (multiple independent walk-forward windows) ---", rolling_jobs(cfg),
               "No completed multi-symbol rolling validation found -- run 04_multi_rolling_validation_cli.exe "
               "first if you want this stronger source too (optional; the standard-backtest analysis above "
               "still stands on its own)."),
    ]
    run_plans(plans)


if __name__ == "__main__":
    main()
