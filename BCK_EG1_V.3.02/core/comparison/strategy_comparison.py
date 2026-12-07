"""Cross-strategy comparison: which registered strategy's out-of-sample
rolling-validation performance is actually strongest.

Reads each strategy's ALREADY-COMPUTED rolling-validation walk-forward
out-of-sample output (the most rigorous evaluation this engine produces --
paired windows, never trained on the data being scored) rather than a single
in-sample/out-of-sample split, so this compares strategies on genuinely
unseen data, not overfitting.

Per strategy, reads:
    {output_root}/{strategy}/rolling_validation/{label}/02_walk_forward/
        combined/out_of_sample/csv/summary_out_of_sample.csv
        combined/out_of_sample/csv/trades_out_of_sample.csv
(label defaults to "MULTI_ROLLING_VALIDATION" -- the shared-account portfolio
run every symbol trades under). A strategy with no rolling-validation run for
that label yet is skipped with a clear message, not an error.

Writes to comparisons_root (config.json's paths.comparisons_root):
    comparison_table.csv                -- one row per strategy, every metric
    charts/equity_curves.png            -- overlaid OOS equity curves
    charts/metric_comparison.png        -- profit factor / sharpe / win rate / return, grouped bars
    charts/risk_metrics_comparison.png  -- sortino / calmar / ulcer index / max DD duration / skew / CVaR
    charts/symbol_breakdown.png         -- net P&L per symbol per strategy (where each wins/loses)
    charts/drawdown_comparison.png      -- max drawdown per strategy
    charts/crisis_vs_normal.png         -- win rate & net P&L during known market crashes vs normal periods
    insights.md                         -- plain-language ranking + narrative

The advanced metrics (sortino_ratio, calmar_ratio, max_drawdown_duration_days,
ulcer_index, skewness, excess_kurtosis, value_at_risk_95,
conditional_value_at_risk_95) and max_drawdown_pct itself all come straight
from each strategy's own summary_out_of_sample.csv -- computed once by
core/metrics/metrics.py (added 2026-09-11 alongside this), not recomputed
here, so there's exactly one implementation of each formula to keep correct.

Crisis-vs-normal analysis reuses core/analysis/market_events.py's curated
22-event crash/geopolitical-shock database (2000-2026) rather than
maintaining a second copy of that list here -- the per-strategy standard/
rolling reports already use the same source for their own seasonal-regime
charts (core/reporting/trade_analysis.py).
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from core.analysis.market_events import events_overlapping
from core.config.config_loader import get_trading_params
from core.reporting import mpl_setup  # noqa: F401 -- Agg backend before pyplot
import core.reporting.winlong  # noqa: F401 -- long-path-safe savefig/to_csv
import matplotlib.pyplot as plt

DEFAULT_LABEL = "MULTI_ROLLING_VALIDATION"

# Consistent per-strategy color across every chart so a strategy is visually
# identifiable at a glance -- assigned by discovery order, cycled if there
# are ever more strategies than colors.
_PALETTE = ["#2E75B6", "#C0504D", "#70AD47", "#7030A0", "#E1A100", "#31859C"]


def _oos_csv_dir(results_root: Path, strategy: str, label: str) -> Path:
    return results_root / strategy / "rolling_validation" / label / "02_walk_forward" / "combined" / "out_of_sample" / "csv"


def discover_strategies(results_root: Path, label: str = DEFAULT_LABEL) -> list[str]:
    """Every subfolder of results_root with a summary_out_of_sample.csv for
    `label`, sorted alphabetically. Does not assume any fixed strategy list --
    a new strategy is picked up automatically once it has a rolling-validation
    run under this label."""
    if not results_root.is_dir():
        return []
    found = []
    for entry in sorted(results_root.iterdir()):
        if entry.is_dir() and (_oos_csv_dir(results_root, entry.name, label) / "summary_out_of_sample.csv").exists():
            found.append(entry.name)
    return found


def load_strategy_data(results_root: Path, strategy: str, label: str = DEFAULT_LABEL) -> tuple[dict, pd.DataFrame]:
    """(summary dict, trades dataframe) for one strategy. Trades are sorted by
    date -- rolling-validation windows are stitched in window order, not
    necessarily calendar order."""
    csv_dir = _oos_csv_dir(results_root, strategy, label)
    summary = pd.read_csv(csv_dir / "summary_out_of_sample.csv").iloc[0].to_dict()
    trades = pd.read_csv(csv_dir / "trades_out_of_sample.csv", parse_dates=["date"]).sort_values("date")
    return summary, trades


def build_comparison_table(strategies: dict[str, tuple[dict, pd.DataFrame]]) -> pd.DataFrame:
    """One row per strategy: every summary_out_of_sample.csv metric (profit
    factor, sharpe/sortino/calmar, max_drawdown_pct, etc. -- all computed by
    core/metrics/metrics.py, not here) plus a composite_score (mean of each
    metric's rank, normalized 0-1, higher = stronger; profit_factor/
    sharpe_ratio/sortino_ratio/total_return/win_rate count up, max_drawdown_pct
    counts down). Ties broken by profit_factor."""
    rows = []
    for name, (summary, _trades) in strategies.items():
        row = dict(summary)
        row["strategy"] = name
        rows.append(row)
    table = pd.DataFrame(rows).set_index("strategy")

    # sortino_ratio etc. are only in summary_out_of_sample.csv once a strategy
    # has been rolling-validated with the current core/metrics/metrics.py --
    # an older CSV on disk just won't have the column yet, not a bug. Skip
    # ranking on whatever a strategy's CSV doesn't have rather than erroring.
    score_cols_up = [c for c in ("profit_factor", "sharpe_ratio", "sortino_ratio", "total_return", "win_rate")
                      if c in table.columns]
    score_cols_down = [c for c in ("max_drawdown_pct",) if c in table.columns]
    n = len(table)
    if n > 1:
        ranks = pd.DataFrame(index=table.index)
        for col in score_cols_up:
            ranks[col] = table[col].rank(ascending=True, method="average") / n
        for col in score_cols_down:
            ranks[col] = table[col].rank(ascending=False, method="average") / n
        table["composite_score"] = ranks.mean(axis=1)
    else:
        table["composite_score"] = 1.0

    return table.sort_values("composite_score", ascending=False)


def _colors(names) -> dict[str, str]:
    """Assigns each strategy a color by ALPHABETICAL name order, not
    whatever order `names` happens to be in -- callers pass discovery order
    in some charts and composite-score-sorted order in others, and a
    strategy must get the same color in every chart regardless."""
    return {name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(sorted(names))}


def _finite_bar(values: list[float], fmt: str) -> tuple[list[float], list[str]]:
    """Cap +/-inf to a visible finite bar height and label it explicitly,
    instead of handing matplotlib an infinite coordinate.

    profit_factor (core/metrics/metrics.py) returns +inf when a strategy's
    out-of-sample run has zero losing trades -- rare but real. Confirmed by
    direct testing (2026-09-12, see core/reporting/trade_analysis.py's copy
    of this helper) that an inf bar height doesn't just render oddly in its
    own panel: it silently corrupts matplotlib's Agg rendering of OTHER
    subplots in the same figure too. Always sanitize before ax.bar()."""
    finite = [v for v in values if np.isfinite(v)]
    cap = (max((abs(v) for v in finite), default=1.0) or 1.0) * 1.5
    display, labels = [], []
    for v in values:
        if v == float("inf"):
            display.append(cap)
            labels.append("∞ (no losses)")
        elif v == float("-inf"):
            display.append(-cap)
            labels.append("-∞")
        elif not np.isfinite(v):
            display.append(0.0)
            labels.append("n/a")
        else:
            display.append(v)
            labels.append(fmt.format(v))
    return display, labels


def _account_size() -> float:
    """The account size set in config.json (trading.initial_capital) -- the equity chart is drawn in real
    dollars from this, not a synthetic 10,000 base."""
    return float(get_trading_params().get("initial_capital", 10_000.0))


def _chained_equity(trades: pd.DataFrame, start_capital: float | None = None) -> pd.Series:
    """Rolling-validation windows are independent OOS folds, each starting
    fresh at its own capital -- trades_out_of_sample.csv's capital_after
    resets at every window boundary, which turns a plain plot of it into a
    misleading sawtooth (capital appears to crash and instantly recover at
    every window edge, when nothing actually happened). Reconstructs each
    trade's own fractional return (pnl / capital_before, where
    capital_before = capital_after - pnl is exact per row regardless of any
    reset before it) and chains those returns into one continuously
    compounding curve, as if reinvested straight through every window
    boundary -- the standard way to visualize walk-forward OOS performance
    and the only way these curves are actually comparable across strategies.
    Starts from the configured account size, so the y axis reads actual account dollars."""
    if start_capital is None:
        start_capital = _account_size()
    capital_before = trades["capital_after"] - trades["pnl"]
    trade_return = trades["pnl"] / capital_before
    return start_capital * (1.0 + trade_return).cumprod()


def plot_equity_curves(strategies: dict[str, tuple[dict, pd.DataFrame]], out_dir: Path) -> Path:
    colors = _colors(strategies.keys())
    plt.figure(figsize=(13, 6.5))
    for name, (_, trades) in strategies.items():
        equity = _chained_equity(trades)
        plt.plot(trades["date"], equity, linewidth=2, label=name, color=colors[name])
    plt.title("Out-of-Sample Equity Curves (rolling-validation walk-forward, chained returns)")
    plt.xlabel("Date")
    plt.ylabel(f"Account Equity (USD) -- starting ${_account_size():,.0f}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = out_dir / "equity_curves.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_metric_comparison(table: pd.DataFrame, out_dir: Path) -> Path:
    colors = _colors(table.index)
    metrics = [
        ("profit_factor", "Profit Factor"),
        ("sharpe_ratio", "Sharpe Ratio"),
        ("win_rate", "Win Rate"),
        ("total_return", "Total Return"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (col, title) in zip(axes.flat, metrics):
        raw = table[col]
        fmt = "{:.1%}" if col in ("win_rate", "total_return") else "{:.2f}"
        values, labels = _finite_bar(list(raw.values), fmt)
        bars = ax.bar(raw.index, values, color=[colors[s] for s in raw.index])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(alpha=0.3, axis="y")
        for bar, label in zip(bars, labels):
            ax.annotate(label, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9)
    fig.suptitle("Key Metrics -- Out-of-Sample", fontsize=14)
    fig.tight_layout()
    path = out_dir / "metric_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_symbol_breakdown(strategies: dict[str, tuple[dict, pd.DataFrame]], out_dir: Path) -> Path:
    """Net P&L per symbol per strategy -- directly answers "where does each
    model win or lose", not just an aggregate number."""
    colors = _colors(strategies.keys())
    per_symbol = {name: trades.groupby("symbol")["pnl"].sum() for name, (_, trades) in strategies.items()}
    symbols = sorted(set().union(*(s.index for s in per_symbol.values())))

    x = np.arange(len(symbols))
    n = len(strategies)
    width = 0.8 / max(n, 1)
    plt.figure(figsize=(max(10, 2.2 * len(symbols)), 6.5))
    for i, (name, series) in enumerate(per_symbol.items()):
        values = [series.get(sym, 0.0) for sym in symbols]
        offset = (i - (n - 1) / 2) * width
        bars = plt.bar(x + offset, values, width=width, label=name, color=colors[name])
        for bar, v in zip(bars, values):
            plt.annotate(f"${v:,.0f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                         ha="center", va="bottom" if v >= 0 else "top", fontsize=8, rotation=90)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xticks(x, symbols)
    plt.title("Net P&L by Symbol -- Out-of-Sample")
    plt.ylabel("Net P&L ($)")
    plt.grid(alpha=0.3, axis="y")
    plt.legend()
    plt.tight_layout()
    path = out_dir / "symbol_breakdown.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_drawdown_comparison(table: pd.DataFrame, out_dir: Path) -> Path | None:
    """None if max_drawdown_pct isn't in the table yet -- a strategy's
    summary_out_of_sample.csv only has it once rerun with the current
    core/metrics/metrics.py; an older CSV on disk just won't have the column."""
    if "max_drawdown_pct" not in table.columns:
        print("Chart skipped: drawdown_comparison.png (max_drawdown_pct not available -- rerun rolling validation)")
        return None
    colors = _colors(table.index)
    plt.figure(figsize=(9, 6))
    values = table["max_drawdown_pct"]
    bars = plt.bar(values.index, values.values * 100, color=[colors[s] for s in values.index])
    for bar, v in zip(bars, values.values):
        plt.annotate(f"{v:.1%}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     ha="center", va="bottom", fontsize=9)
    plt.title("Max Drawdown -- Out-of-Sample (lower is better)")
    plt.ylabel("Max Drawdown (%)")
    plt.xticks(rotation=20)
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    path = out_dir / "drawdown_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_risk_metrics_comparison(table: pd.DataFrame, out_dir: Path) -> Path:
    """The metrics plot_metric_comparison doesn't have room for -- deeper risk
    characterization than profit factor / Sharpe / win rate / return alone."""
    colors = _colors(table.index)
    metrics = [
        ("sortino_ratio", "Sortino Ratio (downside risk only)", "{:.2f}"),
        ("calmar_ratio", "Calmar Ratio (return / max DD)", "{:.2f}"),
        ("ulcer_index", "Ulcer Index (lower is better)", "{:.2f}"),
        ("max_drawdown_duration_days", "Longest Drawdown (days, lower is better)", "{:.0f}"),
        ("skewness", "Return Skewness (+ = fat right tail)", "{:.2f}"),
        ("conditional_value_at_risk_95", "95% CVaR -- avg loss in worst 5% of trades", "{:.1%}"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for ax, (col, title, fmt) in zip(axes.flat, metrics):
        if col not in table.columns:
            ax.axis("off")
            ax.set_title(f"{title}\n(not available)")
            continue
        values = table[col]
        bars = ax.bar(values.index, values.values, color=[colors[s] for s in values.index])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(alpha=0.3, axis="y")
        ax.axhline(0, color="black", linewidth=0.6)
        for bar, v in zip(bars, values.values):
            ax.annotate(fmt.format(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    fig.suptitle("Risk-Adjusted & Distribution Metrics -- Out-of-Sample", fontsize=14)
    fig.tight_layout()
    path = out_dir / "risk_metrics_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _tag_crisis(trades: pd.DataFrame) -> pd.Series:
    """True/False per trade -- does its date overlap a known market
    crash/geopolitical-shock window (core/analysis/market_events.py)."""
    dates = pd.to_datetime(trades["date"]).dt.date
    cache: dict = {}

    def is_crisis(d) -> bool:
        if d not in cache:
            cache[d] = bool(events_overlapping(d, d))
        return cache[d]

    return dates.map(is_crisis)


def plot_crisis_vs_normal(strategies: dict[str, tuple[dict, pd.DataFrame]], out_dir: Path) -> Path:
    """Win rate and net P&L during known crash/geopolitical-shock periods vs
    normal periods, per strategy -- "performance around major crashes",
    across strategies rather than the per-strategy version already drawn
    into each standard/rolling report (core/reporting/trade_analysis.py's
    _plot_regime_comparison), which can't compare strategies against each
    other side by side."""
    colors = _colors(strategies.keys())
    names = sorted(strategies.keys())

    win_rates = {"Crisis": [], "Normal": []}
    net_pnls = {"Crisis": [], "Normal": []}
    counts = {"Crisis": [], "Normal": []}
    for name in names:
        _, trades = strategies[name]
        is_crisis = _tag_crisis(trades)
        for group_name, mask in (("Crisis", is_crisis), ("Normal", ~is_crisis)):
            subset = trades.loc[mask]
            counts[group_name].append(len(subset))
            win_rates[group_name].append(float((subset["pnl"] > 0).mean()) if len(subset) else 0.0)
            net_pnls[group_name].append(float(subset["pnl"].sum()) if len(subset) else 0.0)

    x = np.arange(len(names))
    width = 0.35
    fig, (ax_wr, ax_pnl) = plt.subplots(1, 2, figsize=(15, 6))

    for ax, data, title, fmt in (
        (ax_wr, win_rates, "Win Rate: Crisis vs Normal Periods", "{:.0%}"),
        (ax_pnl, net_pnls, "Net P&L: Crisis vs Normal Periods", "${:,.0f}"),
    ):
        bars_crisis = ax.bar(x - width / 2, data["Crisis"], width, label="Crisis", color="#c0392b")
        bars_normal = ax.bar(x + width / 2, data["Normal"], width, label="Normal", color="#2980b9")
        for bars, values in ((bars_crisis, data["Crisis"]), (bars_normal, data["Normal"])):
            for bar, v in zip(bars, values):
                ax.annotate(fmt.format(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            ha="center", va="bottom" if v >= 0 else "top", fontsize=8, rotation=90)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.grid(alpha=0.3, axis="y")
        ax.legend()

    n_crisis_trades = counts["Crisis"]
    counts_line = "crisis trade counts: " + ", ".join(f"{n}={c}" for n, c in zip(names, n_crisis_trades))
    # A long strategy-name list can overflow the figure width on one line --
    # wrap it and reserve headroom via the tight_layout rect below, rather
    # than letting matplotlib center-clip an oversized single-line suptitle.
    wrapped_counts = "\n".join(textwrap.wrap(counts_line, width=110))
    fig.suptitle("Crisis-Period Performance -- Out-of-Sample", fontsize=13, y=0.98)
    fig.text(0.5, 0.90, wrapped_counts, ha="center", va="top", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.86 if "\n" in wrapped_counts else 0.90))
    path = out_dir / "crisis_vs_normal.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _fmt_pct(x: float) -> str:
    return f"{x:.1%}"


def write_insights_report(table: pd.DataFrame, strategies: dict[str, tuple[dict, pd.DataFrame]],
                           label: str, out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# Strategy Comparison -- Out-of-Sample Rolling Validation\n")
    lines.append(f"Rolling-validation label compared: `{label}` (walk-forward out-of-sample phase). "
                 f"{len(table)} strategy/strategies compared.\n")

    winner = table.index[0]
    lines.append(f"## Strongest overall: **{winner}**\n")
    lines.append("Ranked by a composite score averaging each strategy's rank across profit factor, Sharpe "
                 "ratio, Sortino ratio, total return, win rate, and (inverted) max drawdown -- not any single "
                 "metric alone, since a strategy can lead on one number and lag badly on another.\n")

    lines.append("## Full ranking\n")
    lines.append("| Rank | Strategy | Composite | Profit Factor | Sharpe | Sortino | Calmar | Win Rate | "
                 "Total Return | Max Drawdown | Trades | Net P&L |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, (name, row) in enumerate(table.iterrows(), start=1):
        max_dd = row.get("max_drawdown_pct")
        max_dd_str = _fmt_pct(max_dd) if max_dd is not None and not pd.isna(max_dd) else "n/a"
        lines.append(
            f"| {i} | {name} | {row['composite_score']:.3f} | {row['profit_factor']:.2f} | "
            f"{row['sharpe_ratio']:.2f} | {row.get('sortino_ratio', float('nan')):.2f} | "
            f"{row.get('calmar_ratio', float('nan')):.2f} | {_fmt_pct(row['win_rate'])} | "
            f"{_fmt_pct(row['total_return'])} | {max_dd_str} | "
            f"{int(row['total_trades'])} | ${row['net_pnl']:,.2f} |"
        )
    lines.append("")

    lines.append("## Where each strategy wins or loses, by symbol\n")
    per_symbol = {name: trades.groupby("symbol")["pnl"].agg(["sum", "count"]) for name, (_, trades) in strategies.items()}
    all_symbols = sorted(set().union(*(s.index for s in per_symbol.values())))
    for sym in all_symbols:
        best_name, best_pnl = None, None
        parts = []
        for name in table.index:
            sdf = per_symbol.get(name)
            pnl = float(sdf.loc[sym, "sum"]) if sdf is not None and sym in sdf.index else 0.0
            n_trades = int(sdf.loc[sym, "count"]) if sdf is not None and sym in sdf.index else 0
            parts.append(f"{name}: ${pnl:,.2f} ({n_trades} trades)")
            if best_pnl is None or pnl > best_pnl:
                best_name, best_pnl = name, pnl
        lines.append(f"- **{sym}** -- best: {best_name} (${best_pnl:,.2f}). " + " | ".join(parts))
    lines.append("")

    lines.append("## Notable single-metric leaders\n")
    lower_is_better = {"max_drawdown_pct", "max_drawdown_duration_days", "ulcer_index",
                        "value_at_risk_95", "conditional_value_at_risk_95"}
    for col, title, fmt in [
        ("profit_factor", "Highest profit factor", "{:.2f}"),
        ("sharpe_ratio", "Highest Sharpe ratio", "{:.2f}"),
        ("sortino_ratio", "Highest Sortino ratio (downside risk only)", "{:.2f}"),
        ("calmar_ratio", "Highest Calmar ratio (return per unit of drawdown)", "{:.2f}"),
        ("win_rate", "Highest win rate", "{:.1%}"),
        ("total_return", "Highest total return", "{:.1%}"),
        ("max_drawdown_pct", "Lowest max drawdown", "{:.1%}"),
        ("max_drawdown_duration_days", "Shortest time spent in a drawdown", "{:.0f} days"),
        ("ulcer_index", "Lowest Ulcer Index (smoothest ride, not just smallest peak drawdown)", "{:.2f}"),
        ("conditional_value_at_risk_95", "Smallest average loss in the worst 5% of trades", "{:.1%}"),
    ]:
        if col not in table.columns:
            continue
        leader = table[col].idxmin() if col in lower_is_better else table[col].idxmax()
        lines.append(f"- {title}: **{leader}** ({fmt.format(table.loc[leader, col])})")
    lines.append("")

    lines.append("## Crisis vs normal periods\n")
    lines.append("Performance during known market crashes/geopolitical shocks "
                 "(core/analysis/market_events.py's curated 2000-2026 event list) vs everything else. "
                 "See charts/crisis_vs_normal.png.\n")
    for name in table.index:
        _, trades = strategies[name]
        is_crisis = _tag_crisis(trades)
        crisis, normal = trades.loc[is_crisis], trades.loc[~is_crisis]
        crisis_wr = float((crisis["pnl"] > 0).mean()) if len(crisis) else float("nan")
        normal_wr = float((normal["pnl"] > 0).mean()) if len(normal) else float("nan")
        crisis_pnl = float(crisis["pnl"].sum()) if len(crisis) else 0.0
        normal_pnl = float(normal["pnl"].sum()) if len(normal) else 0.0
        verdict = "holds up" if (len(crisis) == 0 or crisis_wr >= normal_wr) else "weakens"
        lines.append(
            f"- **{name}** -- crisis: {len(crisis)} trades, "
            f"{'n/a' if len(crisis) == 0 else _fmt_pct(crisis_wr)} win rate, ${crisis_pnl:,.2f} net "
            f"| normal: {len(normal)} trades, {'n/a' if len(normal) == 0 else _fmt_pct(normal_wr)} win rate, "
            f"${normal_pnl:,.2f} net -- win rate {verdict} during crisis periods."
        )
    lines.append("")

    lines.append("## Caveats\n")
    lines.append("- This compares walk-forward **out-of-sample** trades only -- the fairest number this engine "
                 "produces, but still one realized path through history, not a guarantee of future performance.")
    lines.append("- Trade counts differ across strategies (see table above); a strategy with far fewer trades "
                 "has noisier statistics even where it currently leads.")
    lines.append("- Re-run this comparison whenever any strategy's signals or config change -- it always reads "
                 "the latest files on disk, nothing is cached.")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_comparison(results_root: Path, comparisons_root: Path, label: str = DEFAULT_LABEL) -> None:
    strategy_names = discover_strategies(results_root, label)
    if not strategy_names:
        print(f"No strategy has a rolling-validation out-of-sample run for label '{label}' under {results_root}.")
        return
    if len(strategy_names) == 1:
        print(f"Only one strategy ({strategy_names[0]}) has a '{label}' rolling-validation run -- "
              "nothing to compare against yet. Proceeding anyway (single-row report).")

    print(f"Comparing: {', '.join(strategy_names)}")
    strategies = {name: load_strategy_data(results_root, name, label) for name in strategy_names}

    comparisons_root.mkdir(parents=True, exist_ok=True)
    charts_dir = comparisons_root / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    table = build_comparison_table(strategies)
    table.to_csv(comparisons_root / "comparison_table.csv")
    print(f"Comparison table: {comparisons_root / 'comparison_table.csv'}")

    strategies_charts = (plot_equity_curves, plot_symbol_breakdown, plot_crisis_vs_normal)
    for fn in (plot_equity_curves, plot_metric_comparison, plot_risk_metrics_comparison, plot_symbol_breakdown,
               plot_drawdown_comparison, plot_crisis_vs_normal):
        if fn in strategies_charts:
            path = fn(strategies, charts_dir)
        else:
            path = fn(table, charts_dir)
        if path is not None:
            print(f"Chart saved: {path}")

    insights_path = comparisons_root / "insights.md"
    write_insights_report(table, strategies, label, insights_path)
    print(f"Insights report: {insights_path}")

    print(f"\nStrongest overall (composite score): {table.index[0]}")
