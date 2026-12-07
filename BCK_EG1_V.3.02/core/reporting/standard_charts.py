"""The standard chart set for one trades dataframe, as independent plans (see parallel_charts.py).

One place defines which charts a results folder gets and in what order they are drawn, so the three callers --
generate_charts.draw_standard_charts (standard backtests), combined_outputs.write_combined_outputs (rolling
validation) and chart_audit (redraws) -- can never drift apart.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.reporting.parallel_charts import Plan, Task
from core.reporting.trade_analysis import trade_analysis_plan


def standard_plans(trades_df: pd.DataFrame, label: str, out_dir: Path | str, title_suffix: str = "",
                   equity_dir: Path | str | None = None) -> list[Plan]:
    """equity_dir: where the equity curve goes when it lives apart from the rest (rolling validation puts it in
    charts/ and everything else in csv/); defaults to out_dir."""
    kw = {"title_suffix": title_suffix}
    args = (trades_df, label, Path(out_dir))
    plans = [Plan([Task("core.reporting.plotting", "plot_equity_curve", (trades_df, label, Path(equity_dir or out_dir)), kw)])]
    analysis = trade_analysis_plan(trades_df, label, out_dir, title_suffix)
    if analysis is not None:
        plans.append(analysis)
    for module, func in (
        ("core.reporting.trade_analysis", "plot_symbol_breakdown"),
        ("core.reporting.drawdown_recovery", "plot_drawdown_recovery"),
        ("core.reporting.trade_swing", "plot_trade_swing"),
        ("core.reporting.monthly_recovery", "plot_monthly_and_recovery"),
        ("core.reporting.regime_analysis", "plot_regime_analysis"),
    ):
        plans.append(Plan([Task(module, func, args, kw)]))
    return plans
