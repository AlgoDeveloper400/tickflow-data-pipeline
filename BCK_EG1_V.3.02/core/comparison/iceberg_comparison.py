"""Iceberg vs Normal (single-fill) execution comparison.

Compares a REAL "standard/<label>" tree against its "standard_iceberg"
sibling (see core::execution::iceberg_mode_suffix on the C++ side -- that's
what produces the *_iceberg tree this module reads; it never touches signals
or re-runs the engine). Both trees must already exist on disk: run the same
CLI once with the active strategy's enable_iceberg=false, once true, THEN run
this. Deliberately independent of core/comparison/coin_flip_comparison.py --
no shared code, no coin-flip toggle involved (explicit requirement).

Runs the full comparison separately for EVERY phase both trees share --
in-sample (or backtest, if walk_forward.enabled is false) AND out-of-sample
when present -- each written to its own
"Iceberg Vs Normal Comparison/<label>/<phase>/" subfolder, instead of only
comparing whichever one phase happened to be picked.

Trades are PAIRED, not just aggregated into two separate distributions: the
same signal fires in both runs (iceberg only changes HOW an order fills, not
WHICH signals trade), so each normal trade is matched to its iceberg
counterpart by (symbol, bar_time, direction) -- a per-signal identifier, not
just the calendar date -- and the two are compared directly. That gives a
same-trade slippage/commission/spread/pnl DELTA, which is a stronger, more
honest comparison than eyeballing two independent histograms.

Caveat surfaced, not hidden: a "normal" (iceberg-off) run can still contain
partially-filled trades of its own, from the SEPARATE large-lot / market-depth
mechanism (config.json's trading.large_lot_threshold -- iceberg only takes
PRIORITY over that mechanism when enabled, it doesn't disable it for the
normal run). Every comparison here flags how many normal-side trades were
already large-lot partial fills (iceberg_slices > 1 despite iceberg being
off), so a slippage/commission delta is never silently attributed to iceberg
when it was really the pre-existing large-lot path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.config.config_loader import get_strategy_output_root
from core.reporting import mpl_setup  # noqa: F401 -- Agg backend before pyplot
from core.reporting.money_format import abbrev_money
import core.reporting.winlong  # noqa: F401 -- long-path-safe savefig/to_csv
import matplotlib.pyplot as plt

_NORMAL_COLOR = "#2980b9"
_ICEBERG_COLOR = "#e67e22"
_CRISIS_SHADE = "#c0392b"
_COMPARISON_DIR_NAME = "Iceberg Vs Normal Comparison"

_JOIN_KEYS = ["symbol", "bar_time", "direction"]
_DELTA_COLUMNS = ["slippage_usd", "commission_usd", "spread_cost_usd", "pnl"]

# Scorecard metrics: (column, display name, format, higher_is_better).
# profit_factor/sharpe/win_rate/total_return come from core.metrics.metrics
# (full trade set, not the paired subset); avg slippage/commission per trade
# come straight from the raw trades.csv columns.
_SCORECARD_METRICS = [
    ("profit_factor", "Profit Factor", "{:.2f}", True),
    ("sharpe_ratio", "Sharpe Ratio", "{:.2f}", True),
    ("win_rate", "Win Rate", "{:.1%}", True),
    ("total_return", "Total Return", "{:.1%}", True),
    ("avg_slippage_per_trade", "Avg Slippage / Trade", "${:.2f}", False),
    ("avg_commission_per_trade", "Avg Commission / Trade", "${:.2f}", False),
]


def _strategy_root() -> Path:
    return get_strategy_output_root()


def discover_labels() -> list[str]:
    """Every label (symbol, or MULTI_BACKTEST) that has BOTH a normal and an
    iceberg tree already on disk for the active strategy."""
    root = _strategy_root()
    normal_dir = root / "standard"
    iceberg_dir = root / "standard_iceberg"
    if not (normal_dir.is_dir() and iceberg_dir.is_dir()):
        return []
    normal_labels = {p.name for p in normal_dir.iterdir() if p.is_dir()}
    iceberg_labels = {p.name for p in iceberg_dir.iterdir() if p.is_dir()}
    return sorted(normal_labels & iceberg_labels)


_PHASE_LABELS = {"in_sample": "In-Sample", "backtest": "Backtest", "out_of_sample": "Out-of-Sample"}


def _available_phases(base: Path) -> dict[str, Path]:
    """Every phase CSV that actually exists for this tree: "in_sample" OR
    "backtest" (mutually exclusive -- whichever walk_forward.enabled
    produced), PLUS "out_of_sample" when walk-forward is on. Returns every
    phase found (not just one) so compare() can run the full comparison for
    BOTH in-sample and out-of-sample separately, instead of picking only
    out-of-sample and silently dropping in-sample."""
    phases: dict[str, Path] = {}
    for name in ("in_sample", "backtest"):
        p = base / name / "trades.csv"
        if p.exists():
            phases[name] = p
            break
    oos = base / "out_of_sample" / "trades_out_of_sample.csv"
    if oos.exists():
        phases["out_of_sample"] = oos
    return phases


def _read_trades(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run the same CLI once with enable_iceberg=false, once true, "
            f"(strategies/<name>/config.json) then retry -- whichever tree is missing."
        )
    return pd.read_csv(csv_path)


def _initial_capital(trades: pd.DataFrame) -> float:
    return float(trades["capital_after"].iloc[0] - trades["pnl"].iloc[0])


def _pair_trades(normal: pd.DataFrame, iceberg: pd.DataFrame) -> pd.DataFrame:
    """Inner-joins the two trees on (symbol, bar_time, direction) -- the same
    signal, filled two different ways. Trades that only exist on one side
    (e.g. one run rejected a fill the other took) are dropped from the paired
    set and counted separately by the caller.

    Also computes PER-LOT deltas (raw delta / that signal's own lot size),
    not just the raw dollar delta: a strategy with engine-wide lot_scaling
    (config.json's lot_scaling section) trades ever-larger lots as the
    account compounds, and slippage/commission scale with lot size by
    construction -- so a raw-dollar time series is dominated by HOW BIG the
    trade was, not by whether slicing it actually changed fill quality. Per-
    lot strips that out. lot_size is averaged across the two sides (they're
    normally equal -- iceberg only changes how a signal's lots are FILLED,
    not the signal's own total lot size -- averaging just guards against the
    tiny rounding iceberg's chunk-sum can introduce)."""
    cols = _JOIN_KEYS + _DELTA_COLUMNS + ["iceberg_slices", "lot_size"]
    n = normal[cols].copy()
    i = iceberg[cols].copy()
    paired = n.merge(i, on=_JOIN_KEYS, suffixes=("_normal", "_iceberg"), how="inner")
    for col in _DELTA_COLUMNS:
        paired[f"{col}_delta"] = paired[f"{col}_iceberg"] - paired[f"{col}_normal"]
    avg_lots = ((paired["lot_size_normal"] + paired["lot_size_iceberg"]) / 2.0).replace(0.0, np.nan)
    for col in _DELTA_COLUMNS:
        paired[f"{col}_delta_per_lot"] = paired[f"{col}_delta"] / avg_lots
    return paired


def _finite_bar(values: list[float], fmt: str) -> tuple[list[float], list[str]]:
    """profit_factor can be +inf (zero losing trades) -- handing that
    straight to ax.bar() doesn't just look odd in its own panel, it silently
    corrupts matplotlib's Agg rendering of OTHER subplots in the same figure
    too (confirmed 2026-09 elsewhere in this codebase). Cap it to a visible
    finite height and label it. Copied, not imported, from
    core/comparison/coin_flip_comparison.py's identical helper -- kept fully
    independent by design that this module not touch
    anything coin-flip-related."""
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


def _metrics_from_trades(trades: pd.DataFrame, initial_capital: float) -> dict:
    """Standard performance metrics for the scorecard, PLUS the two
    execution-cost averages the user specifically asked to compare."""
    from core.metrics.metrics import compute_all_metrics, win_rate as calc_win_rate

    metrics = compute_all_metrics(trades, initial_capital)
    metrics["win_rate"] = calc_win_rate(trades["pnl"].to_numpy(dtype=np.float64))
    metrics["avg_slippage_per_trade"] = float(trades["slippage_usd"].mean())
    metrics["avg_commission_per_trade"] = float(trades["commission_usd"].mean())
    return metrics


def _initial_capital(trades: pd.DataFrame) -> float:
    return float(trades["capital_after"].iloc[0] - trades["pnl"].iloc[0])


def _split_crisis_normal(paired: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits the PAIRED trades into "crisis quarter" vs "normal quarter"
    subsets using the engine's existing curated crash/shock calendar
    (core/analysis/market_events.py -- the same list core/reporting/
    trade_analysis.py's regime charts use), keyed off each trade's own
    bar_time. Answers "how well do fills compare during crashes vs normal
    times" directly, rather than just eyeballing the full time series."""
    from core.analysis.market_events import label_quarter

    dt = pd.to_datetime(paired["bar_time"])
    quarter_key = list(zip(dt.dt.year, (dt.dt.month - 1) // 3 + 1))
    is_crisis = pd.Series([label_quarter(y, q) != "Normal" for y, q in quarter_key], index=paired.index)
    return paired.loc[is_crisis], paired.loc[~is_crisis]


def _plot_equity_overlay(normal: pd.DataFrame, iceberg: pd.DataFrame, title: str, out_path: Path) -> Path:
    """Actual account equity ($), not a chained/normalized curve: unlike
    core/comparison/strategy_comparison.py's rolling-validation equity (many
    windows, each resetting capital_after back to a baseline -- chaining is
    required there to avoid a misleading sawtooth), this compares a SINGLE
    continuous standard-backtest phase per call (compare() now runs one
    comparison per phase instead of concatenating in-sample/out-of-sample),
    so capital_after never resets mid-chart. Both runs also share the same
    config.json initial_capital, so the real dollar curves overlay directly
    and meaningfully -- no need to normalize to a synthetic $10,000 base."""
    plt.figure(figsize=(13, 6.5))
    for name, trades, color in (("Normal (single fill)", normal, _NORMAL_COLOR),
                                 ("Iceberg (sliced)", iceberg, _ICEBERG_COLOR)):
        plt.plot(pd.to_datetime(trades["date"]), trades["capital_after"], linewidth=2, label=name, color=color)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Account Equity ($)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def _plot_delta_distributions(paired: pd.DataFrame, title: str, out_path: Path) -> Path:
    """One panel per cost column: histogram of the PAIRED delta (iceberg -
    normal) for that same signal, PER LOT (see _pair_trades' docstring for
    why raw-dollar deltas are dominated by lot size, not fill quality, on a
    strategy with account-growth lot_scaling). A delta of exactly 0
    everywhere would mean slicing made no difference at all; the point of
    this chart is to show whether that's actually true."""
    panels = [
        ("slippage_usd_delta_per_lot", "Slippage delta / lot (iceberg - normal)"),
        ("commission_usd_delta_per_lot", "Commission delta / lot (iceberg - normal)"),
        ("spread_cost_usd_delta_per_lot", "Spread cost delta / lot (iceberg - normal)"),
        ("pnl_delta_per_lot", "Net PnL delta / lot (iceberg - normal)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, (col, panel_title) in zip(axes.flat, panels):
        values = paired[col].dropna().to_numpy(dtype=np.float64)
        n_bins = min(40, max(10, len(values) // 20))
        ax.hist(values, bins=n_bins, color=_ICEBERG_COLOR, edgecolor="white", alpha=0.85)
        mean_v = float(values.mean()) if len(values) else 0.0
        ax.axvline(0.0, color="black", linewidth=1.0, linestyle="-")
        ax.axvline(mean_v, color=_NORMAL_COLOR, linewidth=2, linestyle="--",
                   label=f"Mean delta/lot: {abbrev_money(mean_v)}")
        ax.set_title(panel_title, fontsize=10)
        ax.set_xlabel("$ per lot (positive = iceberg cost/pnl higher)")
        ax.set_ylabel("How many trades")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_totals_bars(normal: pd.DataFrame, iceberg: pd.DataFrame, title: str, out_path: Path) -> Path:
    panels = [
        ("slippage_usd", "Total slippage"),
        ("commission_usd", "Total commission"),
        ("spread_cost_usd", "Total spread cost"),
        ("pnl", "Net PnL"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, (col, panel_title) in zip(axes, panels):
        values = [float(normal[col].sum()), float(iceberg[col].sum())]
        bars = ax.bar(["Normal", "Iceberg"], values, color=[_NORMAL_COLOR, _ICEBERG_COLOR], edgecolor="white")
        for bar, v in zip(bars, values):
            ax.annotate(abbrev_money(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom" if bar.get_height() >= 0 else "top", fontsize=9)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(panel_title, fontsize=10)
        ax.set_ylabel("$")  # triggers mpl_setup's auto K/M/B tick formatting
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_scorecard(normal_metrics: dict, iceberg_metrics: dict, title: str, out_path: Path) -> tuple[Path, int, int]:
    """Head-to-head bar chart across the 6 scorecard metrics, PLUS the
    explicit "which is the better option" verdict the user asked for --
    counts how many metrics each side wins (higher-is-better metrics go to
    whichever is bigger, lower-is-better to whichever is smaller) and
    annotates the winner directly on the figure."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    normal_wins = 0
    iceberg_wins = 0
    for ax, (col, panel_title, fmt, higher_better) in zip(axes.flat, _SCORECARD_METRICS):
        raw = [normal_metrics.get(col, 0.0), iceberg_metrics.get(col, 0.0)]
        values, labels = _finite_bar(raw, fmt)
        bars = ax.bar(["Normal", "Iceberg"], values, color=[_NORMAL_COLOR, _ICEBERG_COLOR], edgecolor="white")
        ax.set_title(panel_title, fontsize=10)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.grid(alpha=0.3, axis="y")
        for bar, label in zip(bars, labels):
            ax.annotate(label, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom" if bar.get_height() >= 0 else "top", fontsize=9)

        n_val, i_val = raw
        if n_val == i_val or not (np.isfinite(n_val) or np.isfinite(i_val)):
            continue
        n_better = (n_val > i_val) if higher_better else (n_val < i_val)
        if n_val == float("inf"):
            n_better = True
        elif i_val == float("inf"):
            n_better = False
        if n_better:
            normal_wins += 1
        else:
            iceberg_wins += 1

    winner = "Iceberg" if iceberg_wins > normal_wins else ("Normal" if normal_wins > iceberg_wins else "Tied")
    fig.text(0.5, 0.02, f"Verdict: {winner} wins {max(normal_wins, iceberg_wins)} of {normal_wins + iceberg_wins} "
                        f"decided metrics (Normal {normal_wins} -- Iceberg {iceberg_wins}).",
              ha="center", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path, normal_wins, iceberg_wins


def _plot_pnl_vs_cost_scatter(normal: pd.DataFrame, iceberg: pd.DataFrame, title: str, out_path: Path) -> Path:
    """Does a costlier fill actually correspond to a worse trade? Every real
    trade from BOTH full trade sets (not just the paired subset -- more
    points, includes signals that only filled on one side), slippage/
    commission PER LOT on the x-axis, that trade's own PnL PER LOT on the
    y-axis. Both axes normalized (see _pair_trades' docstring): plotting raw
    dollars here would mostly just show "bigger lots have bigger pnl AND
    bigger slippage," a scale correlation, not a fill-quality one."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, cost_col, cost_label in ((axes[0], "slippage_usd", "Slippage $ / lot"), (axes[1], "commission_usd", "Commission $ / lot")):
        for name, trades, color in (("Normal", normal, _NORMAL_COLOR), ("Iceberg", iceberg, _ICEBERG_COLOR)):
            lots = trades["lot_size"].replace(0.0, np.nan)
            ax.scatter(trades[cost_col] / lots, trades["pnl"] / lots, color=color, alpha=0.5, s=22, label=name)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xlabel(cost_label)
        ax.set_ylabel("Trade PnL $ / lot")
        ax.set_title(f"PnL/lot vs {cost_label}", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_crisis_vs_normal(paired: pd.DataFrame, title: str, out_path: Path) -> Path:
    """Splits the PAIRED per-trade deltas by known crisis quarter vs normal
    quarter (core/analysis/market_events.py) -- does slicing help or hurt
    MORE specifically during real historical crashes, not just on average?
    PER LOT throughout (see _pair_trades' docstring): a strategy with
    account-growth lot_scaling trades much bigger lots later in its history,
    and crisis quarters here happen to sit later too, so a raw-dollar
    comparison would really just be measuring whether the later trades were
    bigger, not whether fills behaved differently during a crash."""
    crisis, normal_period = _split_crisis_normal(paired)
    panels = [
        ("slippage_usd_delta_per_lot", "Slippage delta / lot"),
        ("commission_usd_delta_per_lot", "Commission delta / lot"),
        ("spread_cost_usd_delta_per_lot", "Spread cost delta / lot"),
        ("pnl_delta_per_lot", "PnL delta / lot"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle(f"{title} (n={len(crisis)} crisis-quarter / {len(normal_period)} normal-quarter paired trades)",
                 fontsize=13, fontweight="bold")
    for ax, (col, panel_title) in zip(axes, panels):
        values = [float(crisis[col].mean()) if len(crisis) else 0.0,
                  float(normal_period[col].mean()) if len(normal_period) else 0.0]
        bars = ax.bar(["Crisis quarters", "Normal quarters"], values, color=[_CRISIS_SHADE, _NORMAL_COLOR], edgecolor="white")
        for bar, v in zip(bars, values):
            ax.annotate(abbrev_money(v), (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom" if bar.get_height() >= 0 else "top", fontsize=9)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(f"Mean {panel_title.lower()} (iceberg - normal)", fontsize=9)
        ax.set_ylabel("$")
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_regime_deltas_over_time(paired: pd.DataFrame, title: str, out_path: Path) -> Path:
    """Per-trade slippage/commission delta PER LOT (see _pair_trades'
    docstring -- raw dollars would just track lot_scaling's account growth,
    not fill quality) plotted against real calendar time, with known crisis
    periods shaded -- same axvspan technique as core/reporting/
    trade_analysis.py's _plot_risk_metrics_over_time. Markers only, NO
    connecting line: trades are irregular and sparse (weeks or months apart),
    so a line drawn between two isolated events implies a trend or gradual
    drift that didn't happen -- nothing occurred in the gap, it's two
    unrelated data points."""
    from core.analysis.market_events import events_overlapping

    ts = paired.assign(bar_dt=pd.to_datetime(paired["bar_time"])).sort_values("bar_dt")
    if ts.empty:
        raise ValueError("no paired trades to plot over time")
    events = events_overlapping(ts["bar_dt"].min().date(), ts["bar_dt"].max().date())

    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, col, panel_title, color in (
        (axes[0], "slippage_usd_delta_per_lot", "Slippage delta / lot over time (iceberg - normal)", "#8e44ad"),
        (axes[1], "commission_usd_delta_per_lot", "Commission delta / lot over time (iceberg - normal)", "#16a085"),
    ):
        for e in events:
            ax.axvspan(max(e.start, ts["bar_dt"].min().date()), min(e.end, ts["bar_dt"].max().date()),
                       color=_CRISIS_SHADE, alpha=0.12, linewidth=0)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.vlines(ts["bar_dt"], 0, ts[col], color=color, linewidth=1.0, alpha=0.6)
        ax.scatter(ts["bar_dt"], ts[col], color=color, s=18, zorder=3)
        ax.set_title(panel_title, fontsize=10)
        ax.set_ylabel("$ / lot")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Shaded bands = known crisis periods overlapping the run ({len(events)} found)")
    return out_path


def _pooled_slippage_per_lot(normal: pd.DataFrame, iceberg: pd.DataFrame) -> pd.DataFrame:
    """Every trade from BOTH full trade sets (not just paired ones -- more
    data, and slice count is what matters here, not which run it came from),
    tagged with its own per-lot slippage and which mode it came from. Split
    out from _plot_slippage_by_mode so the grouping math is directly
    testable without touching matplotlib."""
    combined = pd.concat([
        normal.assign(mode="Normal", slippage_per_lot=normal["slippage_usd"] / normal["lot_size"].replace(0.0, np.nan)),
        iceberg.assign(mode="Iceberg", slippage_per_lot=iceberg["slippage_usd"] / iceberg["lot_size"].replace(0.0, np.nan)),
    ], ignore_index=True)
    return combined.dropna(subset=["slippage_per_lot"])


def _plot_slippage_by_mode(normal: pd.DataFrame, iceberg: pd.DataFrame, title: str, out_path: Path) -> Path:
    """The comparison that actually matters: Normal mode (one order per
    trade, by definition) vs Iceberg mode (iceberg_num_orders orders per
    trade -- fixed per strategy, so read off the realized data instead of a
    second config file: virtually every iceberg trade lands on the same
    iceberg_slices value, so its mode is that count). Two bars, not a
    per-slice-count breakdown -- that earlier framing pooled both runs by
    REALIZED fill count, which mixed iceberg's own slicing with the
    SEPARATE large-lot/market-depth mechanism (config.json trading.
    large_lot_threshold) that can also split a normal-mode trade. Grouping
    by mode instead keeps the comparison to what the user actually asked:
    normal (1 order) vs iceberg (X orders). Per-lot slippage throughout
    (see _pair_trades' docstring -- raw dollars conflate slicing with lot
    size). The large-lot caveat isn't hidden: n_normal_partial trades in
    the Normal bar/points were already split by that separate mechanism."""
    combined = _pooled_slippage_per_lot(normal, iceberg)
    iceberg_order_count = int(iceberg["iceberg_slices"].mode().iloc[0]) if not iceberg.empty else 1
    n_normal_partial = int((normal["iceberg_slices"] > 1).sum())

    modes = ["Normal", "Iceberg"]
    colors = [_NORMAL_COLOR, _ICEBERG_COLOR]
    bar_labels = ["Normal\n(1 order)", f"Iceberg\n({iceberg_order_count} orders)"]
    stats = combined.groupby("mode")["slippage_per_lot"].agg(["mean", "count"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    ax = axes[0]
    bars = ax.bar(bar_labels, [stats.loc[m, "mean"] for m in modes], color=colors, edgecolor="white")
    for bar, m in zip(bars, modes):
        ax.annotate(f"n={int(stats.loc[m, 'count'])}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Mean slippage $ / lot")
    ax.set_title("Mean per-lot slippage: Normal vs Iceberg", fontsize=10)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    rng = np.random.default_rng(0)
    for i, (mode, color) in enumerate(zip(modes, colors)):
        sub = combined[combined["mode"] == mode]
        jitter = (rng.random(len(sub)) - 0.5) * 0.3
        ax.scatter(np.full(len(sub), i) + jitter, sub["slippage_per_lot"], color=color, alpha=0.5, s=20, label=mode)
    ax.set_xticks(range(len(modes)))
    ax.set_xticklabels(bar_labels)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("Slippage $ / lot")
    ax.set_title("Every trade (jittered to show density)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    if n_normal_partial:
        fig.text(0.5, 0.01,
                  f"Note: {n_normal_partial} of {len(normal)} normal-run trades were already partial-filled by the "
                  f"separate large-lot mechanism (iceberg_slices > 1) despite iceberg being off -- not a pure "
                  f"1-order comparison for those trades.", ha="center", fontsize=8, style="italic")
        plt.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    else:
        plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(
        f"  Normal (1 order): mean {stats.loc['Normal', 'mean']:.2f} $/lot over {int(stats.loc['Normal', 'count'])} trades | "
        f"Iceberg ({iceberg_order_count} orders): mean {stats.loc['Iceberg', 'mean']:.2f} $/lot over {int(stats.loc['Iceberg', 'count'])} trades."
    )
    return out_path


def _summary_lines(
    normal: pd.DataFrame,
    iceberg: pd.DataFrame,
    paired: pd.DataFrame,
    normal_wins: int,
    iceberg_wins: int,
) -> list[str]:
    n_normal_partial = int((normal["iceberg_slices"] > 1).sum())
    lines = [
        f"Normal run:  {len(normal)} trades | total slippage {abbrev_money(normal['slippage_usd'].sum())} | "
        f"total commission {abbrev_money(normal['commission_usd'].sum())} | net PnL {abbrev_money(normal['pnl'].sum())}",
        f"Iceberg run: {len(iceberg)} trades | total slippage {abbrev_money(iceberg['slippage_usd'].sum())} | "
        f"total commission {abbrev_money(iceberg['commission_usd'].sum())} | net PnL {abbrev_money(iceberg['pnl'].sum())}",
        f"Paired (same signal, both runs): {len(paired)} trades "
        f"({len(normal) - len(paired)} normal-side / {len(iceberg) - len(paired)} iceberg-side unmatched).",
        f"Per-trade mean deltas, PER LOT (iceberg - normal): slippage {abbrev_money(paired['slippage_usd_delta_per_lot'].mean())}, "
        f"commission {abbrev_money(paired['commission_usd_delta_per_lot'].mean())}, "
        f"spread cost {abbrev_money(paired['spread_cost_usd_delta_per_lot'].mean())}, "
        f"pnl {abbrev_money(paired['pnl_delta_per_lot'].mean())} -- per lot, not raw totals, since raw dollar "
        f"deltas would be dominated by how big each trade's lots were, not by fill quality.",
    ]
    if n_normal_partial > 0:
        lines.append(
            f"CAVEAT: {n_normal_partial} of {len(normal)} trades in the NORMAL run were already partial-filled "
            f"by the separate large-lot/market-depth mechanism (config.json trading.large_lot_threshold), not "
            f"by iceberg -- their slippage/commission difference isn't purely an iceberg effect. See this "
            f"module's docstring."
        )
    slippage_per_lot_normal = paired["slippage_usd_normal"] / ((paired["lot_size_normal"] + paired["lot_size_iceberg"]) / 2.0)
    slippage_worse = paired["slippage_usd_delta_per_lot"].mean() > 0
    slippage_pct_of_normal = abs(paired["slippage_usd_delta_per_lot"].mean()) / max(abs(slippage_per_lot_normal.mean()), 1e-9)
    lines.append(
        f"-> Slicing into iceberg orders made average slippage per lot "
        f"{'WORSE' if slippage_worse else 'better'} by {abbrev_money(abs(paired['slippage_usd_delta_per_lot'].mean()))} "
        f"({slippage_pct_of_normal:.1%} of the normal run's own average per-lot slippage)."
    )

    crisis, normal_period = _split_crisis_normal(paired)
    if len(crisis) > 0 and len(normal_period) > 0:
        lines.append(
            f"Crisis quarters (n={len(crisis)} paired trades) vs normal quarters (n={len(normal_period)}), PER LOT: "
            f"mean slippage delta {abbrev_money(crisis['slippage_usd_delta_per_lot'].mean())} vs "
            f"{abbrev_money(normal_period['slippage_usd_delta_per_lot'].mean())}, mean PnL delta "
            f"{abbrev_money(crisis['pnl_delta_per_lot'].mean())} vs {abbrev_money(normal_period['pnl_delta_per_lot'].mean())}."
        )
    elif len(crisis) == 0:
        lines.append("No paired trades fall inside a known crisis/crash quarter for this run -- crisis-period "
                      "comparison skipped (see core/analysis/market_events.py for the curated list).")

    winner = "Iceberg" if iceberg_wins > normal_wins else ("Normal" if normal_wins > iceberg_wins else "Tied")
    lines.append(
        f"VERDICT: {winner} wins {max(normal_wins, iceberg_wins)} of {normal_wins + iceberg_wins} decided "
        f"scorecard metrics (Normal {normal_wins} -- Iceberg {iceberg_wins}; profit factor, Sharpe, win rate, "
        f"total return, avg slippage/trade, avg commission/trade)."
    )
    return lines


def _compare_phase(label: str, phase_name: str, normal_csv: Path, iceberg_csv: Path, out_dir: Path) -> dict[str, Path]:
    """The full comparison (every chart + summary) for ONE phase. Split out
    of compare() so in-sample and out-of-sample each get their own complete,
    independent comparison instead of one of them being silently dropped."""
    normal = _read_trades(normal_csv)
    iceberg = _read_trades(iceberg_csv)
    paired = _pair_trades(normal, iceberg)
    if paired.empty:
        raise ValueError(
            f"No trades matched between the normal and iceberg trees for {label} ({phase_name}) (joined on "
            f"symbol/bar_time/direction) -- are these really the same signals, just with enable_iceberg flipped?"
        )

    out_dir.mkdir(parents=True, exist_ok=True)

    normal_metrics = _metrics_from_trades(normal, _initial_capital(normal))
    iceberg_metrics = _metrics_from_trades(iceberg, _initial_capital(iceberg))

    phase_label = _PHASE_LABELS.get(phase_name, phase_name)
    title_bit = f"{label} -- Normal vs Iceberg ({phase_label})"
    paths = {
        "equity": _plot_equity_overlay(normal, iceberg, f"{title_bit} (Equity)", out_dir / "equity_overlay.png"),
        "totals": _plot_totals_bars(normal, iceberg, f"{title_bit} (Totals)", out_dir / "totals_comparison.png"),
        "deltas": _plot_delta_distributions(paired, f"{title_bit} (Per-Trade Delta)", out_dir / "delta_distributions.png"),
        "pnl_vs_cost": _plot_pnl_vs_cost_scatter(normal, iceberg, f"{title_bit} (PnL vs Cost)",
                                                  out_dir / "pnl_vs_cost.png"),
        "crisis_vs_normal": _plot_crisis_vs_normal(paired, f"{title_bit} (Crisis vs Normal Quarters)",
                                                    out_dir / "crisis_vs_normal.png"),
        "regime_over_time": _plot_regime_deltas_over_time(paired, f"{title_bit} (Fill Quality Over Time)",
                                                           out_dir / "regime_deltas_over_time.png"),
        "slippage_by_mode": _plot_slippage_by_mode(normal, iceberg, f"{title_bit} (Slippage: Normal vs Iceberg Orders)",
                                                    out_dir / "slippage_normal_vs_iceberg.png"),
    }
    scorecard_path, normal_wins, iceberg_wins = _plot_scorecard(
        normal_metrics, iceberg_metrics, f"{title_bit} (Scorecard)", out_dir / "scorecard.png"
    )
    paths["scorecard"] = scorecard_path

    paired.to_csv(out_dir / "paired_trades.csv", index=False)
    summary = _summary_lines(normal, iceberg, paired, normal_wins, iceberg_wins)
    (out_dir / "summary.txt").write_text("\n".join(summary), encoding="utf-8")

    print(f"\n--- Iceberg vs Normal comparison ({label}, {phase_label}) ---")
    for line in summary:
        print(f"  {line}")
    for name, path in paths.items():
        print(f"  Chart saved ({name}): {path}")
    print(f"  Paired trades CSV: {out_dir / 'paired_trades.csv'}")
    return paths


def compare(label: str, out_dir: Path | None = None) -> dict[str, dict[str, Path]]:
    """label: a symbol (e.g. "XAUUSD") for a single-symbol run, or
    "MULTI_BACKTEST" for a portfolio run. Runs the FULL comparison separately
    for every phase both trees share -- in-sample (or backtest, if walk-
    forward is disabled) AND out-of-sample when present -- rather than only
    comparing one. Returns {phase_name: {chart_name: path}}."""
    root = _strategy_root()
    normal_dir = root / "standard" / label
    iceberg_dir = root / "standard_iceberg" / label

    normal_phases = _available_phases(normal_dir)
    iceberg_phases = _available_phases(iceberg_dir)
    shared_phases = [p for p in normal_phases if p in iceberg_phases]
    if not shared_phases:
        raise FileNotFoundError(
            f"No matching phase found for {label} under both {normal_dir} and {iceberg_dir} -- run the same "
            f"backtest CLI once with enable_iceberg=false, once true, then retry."
        )

    base_out_dir = out_dir or (root / _COMPARISON_DIR_NAME / label)
    results: dict[str, dict[str, Path]] = {}
    errors: list[str] = []
    for phase_name in shared_phases:
        try:
            results[phase_name] = _compare_phase(
                label, phase_name, normal_phases[phase_name], iceberg_phases[phase_name],
                base_out_dir / phase_name,
            )
        except ValueError as exc:
            errors.append(str(exc))
            print(f"Skipped {label} ({_PHASE_LABELS.get(phase_name, phase_name)}): {exc}")

    if not results:
        raise ValueError("; ".join(errors))
    return results
