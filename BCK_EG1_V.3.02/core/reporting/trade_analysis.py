"""Trade-level charts and summary stats for backtest / walk-forward results."""

from __future__ import annotations

from pathlib import Path

from core.reporting import mpl_setup  # noqa: F401  (sets Agg + fast PNG before pyplot)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.reporting.parallel_charts import Plan, Task, run_plans

_MIN_REGIME_TRADES = 5  # below this, VaR/CVaR/skew/kurtosis on a subset are noise, not signal
_EARLY_EXIT = frozenset({"Stop loss", "Breakeven", "Trailing stop", "Take profit", "Margin call"})
_FORCED_EXIT = frozenset({"Daily hard close", "Time exit"})
_COST_COLS = ("commission_usd", "spread_cost_usd", "slippage_usd", "gross_pnl")
_LOSS_BLEED_COLORS = {
    "Commission": "#8e44ad",
    "Spread": "#e67e22",
    "Slippage": "#3498db",
    "Market / strategy": "#c0392b",
}


def _finite_bar(values: list[float], fmt: str) -> tuple[list[float], list[str]]:
    """Cap +/-inf to a visible finite bar height and label it explicitly,
    instead of handing matplotlib an infinite coordinate.

    profit_factor is defined (core/metrics/metrics.py) to return +inf when a
    subset has zero losing trades -- a real, reachable case for a small
    crisis-period sample that happens to be all winners. Confirmed by direct
    testing (2026-09-12) that an inf bar height doesn't just render oddly in
    its own panel: it corrupted matplotlib's Agg rendering for OTHER
    subplots in the same figure too (their x-tick labels silently vanished),
    not just the one with the inf value. Always sanitize before ax.bar()."""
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


def _ensure_cost_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in _COST_COLS:
        if col not in out.columns:
            out[col] = 0.0
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return out


def _add_loss_bleed_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Split losing-trade PnL into commission, spread, slippage, and price movement."""
    out = _ensure_cost_columns(df)
    is_loss = out["pnl"] < 0
    out["loss_total_usd"] = np.where(is_loss, -out["pnl"], 0.0)
    market = (
        out["loss_total_usd"]
        - out["commission_usd"]
        - out["spread_cost_usd"]
        - out["slippage_usd"]
    )
    out["loss_market_usd"] = np.where(is_loss, np.maximum(0.0, market), 0.0)
    return out


def enrich_trades(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Add duration, win flag, and exit grouping columns for analysis."""
    if trades_df.empty:
        return trades_df.copy()

    df = trades_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["is_win"] = df["pnl"] > 0
    df["is_loss"] = df["pnl"] < 0

    if "actual_entry_time" in df.columns and "actual_exit_time" in df.columns:
        entry_dt = pd.to_datetime(df["actual_entry_time"], errors="coerce")
        exit_dt = pd.to_datetime(df["actual_exit_time"], errors="coerce")
        df["duration_hours"] = (exit_dt - entry_dt).dt.total_seconds() / 3600.0
    elif "entry_time" in df.columns and "exit_time" in df.columns:
        entry_dt = pd.to_datetime(
            df["date"].dt.strftime("%Y-%m-%d") + " " + df["entry_time"].astype(str),
            errors="coerce",
        )
        exit_dt = pd.to_datetime(
            df["date"].dt.strftime("%Y-%m-%d") + " " + df["exit_time"].astype(str),
            errors="coerce",
        )
        overnight = exit_dt < entry_dt
        exit_dt = exit_dt.where(~overnight, exit_dt + pd.Timedelta(days=1))
        df["duration_hours"] = (exit_dt - entry_dt).dt.total_seconds() / 3600.0
    else:
        df["duration_hours"] = np.nan

    reason = df["exit_reason"].astype(str)
    df["exit_group"] = np.where(
        reason.isin(_EARLY_EXIT),
        "Stopped (SL / BE / TP / margin)",
        np.where(reason.isin(_FORCED_EXIT), "Forced time exit", "Other"),
    )
    df = _add_loss_bleed_columns(df)
    return df


def compute_trade_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Build a summary table of trade-level statistics."""
    if df.empty:
        return pd.DataFrame()

    total = len(df)
    wins = df[df["is_win"]]
    losses = df[df["is_loss"]]

    def _dur_stats(sub: pd.DataFrame) -> dict:
        d = sub["duration_hours"].dropna()
        if d.empty:
            return {"count": len(sub), "avg_duration_h": np.nan, "median_duration_h": np.nan}
        return {
            "count": len(sub),
            "avg_duration_h": float(d.mean()),
            "median_duration_h": float(d.median()),
        }

    rows = [
        {
            "metric": "total_trades",
            "value": total,
        },
        {
            "metric": "win_rate",
            "value": float((df["pnl"] > 0).sum() / total) if total else 0.0,
        },
        {
            "metric": "net_pnl",
            "value": float(df["pnl"].sum()),
        },
        {
            "metric": "avg_pnl_all",
            "value": float(df["pnl"].mean()),
        },
        {
            "metric": "avg_pnl_winners",
            "value": float(wins["pnl"].mean()) if len(wins) else np.nan,
        },
        {
            "metric": "avg_pnl_losers",
            "value": float(losses["pnl"].mean()) if len(losses) else np.nan,
        },
    ]

    wdur = _dur_stats(wins)
    ldur = _dur_stats(losses)
    rows.extend(
        [
            {"metric": "winner_count", "value": wdur["count"]},
            {"metric": "winner_avg_duration_h", "value": wdur["avg_duration_h"]},
            {"metric": "winner_median_duration_h", "value": wdur["median_duration_h"]},
            {"metric": "loser_count", "value": ldur["count"]},
            {"metric": "loser_avg_duration_h", "value": ldur["avg_duration_h"]},
            {"metric": "loser_median_duration_h", "value": ldur["median_duration_h"]},
        ]
    )

    if "duration_hours" in df.columns:
        all_d = df["duration_hours"].dropna()
        if not all_d.empty:
            rows.append({"metric": "all_avg_duration_h", "value": float(all_d.mean())})
            rows.append({"metric": "all_median_duration_h", "value": float(all_d.median())})

    for reason, grp in df.groupby("exit_reason", sort=False):
        pct = len(grp) / total * 100 if total else 0
        rows.append(
            {
                "metric": f"exit_count__{reason}",
                "value": len(grp),
            }
        )
        rows.append(
            {
                "metric": f"exit_pct__{reason}",
                "value": pct,
            }
        )
        rows.append(
            {
                "metric": f"exit_net_pnl__{reason}",
                "value": float(grp["pnl"].sum()),
            }
        )

    stopped = df[df["exit_group"] == "Stopped (SL / BE / TP / margin)"]
    forced = df[df["exit_group"] == "Forced time exit"]
    rows.append(
        {
            "metric": "stopped_before_time_exit_count",
            "value": len(stopped),
        }
    )
    rows.append(
        {
            "metric": "stopped_before_time_exit_pct",
            "value": len(stopped) / total * 100 if total else 0.0,
        }
    )
    rows.append(
        {
            "metric": "forced_time_exit_count",
            "value": len(forced),
        }
    )
    rows.append(
        {
            "metric": "forced_time_exit_pct",
            "value": len(forced) / total * 100 if total else 0.0,
        }
    )

    ordered = df.sort_values("date")
    win_flags = ordered["is_win"].to_numpy()
    win_streaks, loss_streaks = _streak_lengths(win_flags)
    win_idx = np.flatnonzero(win_flags)
    gaps = _gaps_between_indices(win_idx)
    rows.append({"metric": "longest_win_streak", "value": max(win_streaks) if win_streaks else 0})
    rows.append({"metric": "longest_loss_streak", "value": max(loss_streaks) if loss_streaks else 0})
    rows.append(
        {
            "metric": "avg_win_streak_length",
            "value": float(np.mean(win_streaks)) if win_streaks else 0.0,
        }
    )
    if gaps:
        rows.append({"metric": "median_trades_between_wins", "value": float(np.median(gaps))})
        rows.append(
            {
                "metric": "pct_wins_within_2_trades_of_prior_win",
                "value": sum(1 for g in gaps if g <= 2) / len(gaps) * 100,
            }
        )

    if not losses.empty and "commission_usd" in df.columns:
        total_loss = float(losses["loss_total_usd"].sum())
        comm_loss = float(losses["commission_usd"].sum())
        spread_loss = float(losses["spread_cost_usd"].sum())
        slip_loss = float(losses["slippage_usd"].sum())
        market_loss = float(losses["loss_market_usd"].sum())
        rows.extend(
            [
                {"metric": "losing_trades_total_loss_usd", "value": total_loss},
                {"metric": "losing_trades_commission_usd", "value": comm_loss},
                {"metric": "losing_trades_spread_usd", "value": spread_loss},
                {"metric": "losing_trades_slippage_usd", "value": slip_loss},
                {"metric": "losing_trades_market_usd", "value": market_loss},
            ]
        )
        if total_loss > 0:
            rows.append(
                {
                    "metric": "losing_trades_commission_pct_of_loss",
                    "value": comm_loss / total_loss * 100,
                }
            )
            rows.append(
                {
                    "metric": "losing_trades_spread_pct_of_loss",
                    "value": spread_loss / total_loss * 100,
                }
            )

    return pd.DataFrame(rows)


def _slug(suffix: str) -> str:
    return suffix.replace(" ", "_").replace("-", "_").lower() if suffix else ""


def _prepare_trade_analysis(trades_df: pd.DataFrame, symbol: str, out_dir: Path | str, title_suffix: str = ""):
    """Enrich the trades and write the two CSVs. Returns (df, stats_df, prefix, title_bit, stats_path, enriched_path),
    or None if there are no trades."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = enrich_trades(trades_df)
    if df.empty:
        return None

    stats_df = compute_trade_stats(df)
    slug = _slug(title_suffix)
    prefix = f"{symbol}_" + (f"{slug}_" if slug else "")
    stats_path = out_dir / f"{prefix}trade_analysis_summary.csv"
    stats_df.to_csv(stats_path, index=False)
    enriched_path = out_dir / f"{prefix}trades_enriched.csv"
    df.to_csv(enriched_path, index=False)

    title_bit = f" — {title_suffix}" if title_suffix else ""
    return df, stats_df, prefix, title_bit, stats_path, enriched_path


def _draw_trade_dashboard(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str) -> Path:
    """The six-panel trade analysis dashboard. Returns its PNG path."""
    out_dir = Path(out_dir)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f"{symbol} trade analysis{title_bit}", fontsize=14, fontweight="bold")

    # 1) Simulator exit reason counts
    ax = axes[0, 0]
    exit_counts = df["exit_reason"].value_counts()
    colors = plt.cm.Set3(np.linspace(0, 1, max(len(exit_counts), 1)))
    exit_counts.plot(kind="barh", ax=ax, color=colors)
    ax.set_title("Exits by simulator reason")
    ax.set_xlabel("Trades")
    ax.invert_yaxis()

    # 2) Stopped vs forced time exit
    ax = axes[0, 1]
    grp_counts = df["exit_group"].value_counts()
    ax.pie(
        grp_counts.values,
        labels=grp_counts.index,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#e74c3c", "#3498db", "#95a5a6"][: len(grp_counts)],
    )
    ax.set_title("Stopped vs forced time exit")

    # 3) Trade duration distribution
    ax = axes[0, 2]
    dur = df["duration_hours"].dropna()
    if not dur.empty:
        ax.hist(dur, bins=min(30, max(10, len(dur) // 5)), color="#5dade2", edgecolor="white", alpha=0.85)
        ax.axvline(dur.median(), color="#e67e22", linestyle="--", linewidth=2, label=f"Median {dur.median():.1f}h")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No entry/exit times", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Trade duration (hours)")
    ax.set_xlabel("Hours in trade")

    # 4) Avg duration: winners vs losers
    ax = axes[1, 0]
    winners = df[df["is_win"]]
    losers = df[df["is_loss"]]
    labels = ["Winners", "Losers"]
    avg_dur = [
        winners["duration_hours"].mean() if not winners["duration_hours"].dropna().empty else 0,
        losers["duration_hours"].mean() if not losers["duration_hours"].dropna().empty else 0,
    ]
    avg_pnl = [
        winners["pnl"].mean() if len(winners) else 0,
        losers["pnl"].mean() if len(losers) else 0,
    ]
    bars = ax.bar(labels, avg_dur, color=["#27ae60", "#c0392b"], edgecolor="white")
    ax.set_title("Avg duration & PnL (winners vs losers)")
    ax.set_ylabel("Avg duration (hours)")
    ax2 = ax.twinx()
    ax2.plot(labels, avg_pnl, color="#2c3e50", marker="o", linewidth=2, markersize=8, label="Avg PnL ($)")
    ax2.set_ylabel("Avg PnL ($)")
    for bar, pnl, dur_h in zip(bars, avg_pnl, avg_dur):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{dur_h:.1f}h\n${pnl:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # 5) Net PnL by exit reason
    ax = axes[1, 1]
    pnl_by_exit = df.groupby("exit_reason")["pnl"].sum().sort_values()
    bar_colors = ["#27ae60" if v >= 0 else "#c0392b" for v in pnl_by_exit.values]
    pnl_by_exit.plot(kind="barh", ax=ax, color=bar_colors)
    ax.set_title("Net PnL by exit reason")
    ax.set_xlabel("Net PnL ($)")
    ax.axvline(0, color="black", linewidth=0.8)

    # 6) PnL per trade distribution
    ax = axes[1, 2]
    ax.hist(
        df.loc[df["is_win"], "pnl"],
        bins=20,
        alpha=0.6,
        color="#27ae60",
        label="Winners",
        edgecolor="white",
    )
    ax.hist(
        df.loc[df["is_loss"], "pnl"],
        bins=20,
        alpha=0.6,
        color="#c0392b",
        label="Losers",
        edgecolor="white",
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("PnL distribution")
    ax.set_xlabel("PnL ($)")
    ax.legend()

    plt.tight_layout()
    dash_path = out_dir / f"{prefix}trade_analysis_dashboard.png"
    fig.savefig(dash_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return dash_path


# The independent chart parts that follow the dashboard, in the order they have always been drawn. Each takes
# (df, symbol, out_dir, prefix, title_bit), reads df without changing it, and writes its own files.
_ANALYSIS_PARTS = (
    "_plot_win_clustering",
    "_plot_loss_streak_severity",
    "_plot_seasonal_regime",
    "_plot_regime_comparison",
    "_plot_risk_metrics_scorecard",
    "_plot_risk_metrics_by_regime",
    "_plot_risk_metrics_over_time",
    "_plot_trade_distributions",
)


def trade_analysis_plan(trades_df: pd.DataFrame, symbol: str, out_dir: Path | str, title_suffix: str = "") -> Plan | None:
    """The trade analysis as independent tasks (see parallel_charts.py). plan.result is the dashboard PNG path.
    The enrichment and the two CSVs are written here, before any task runs."""
    prepared = _prepare_trade_analysis(trades_df, symbol, out_dir, title_suffix)
    if prepared is None:
        return None
    df, stats_df, prefix, title_bit, stats_path, enriched_path = prepared
    out_dir = Path(out_dir)
    base = (df, symbol, out_dir, prefix, title_bit)
    module = "core.reporting.trade_analysis"
    tasks = [Task(module, "_draw_trade_dashboard", base)]
    if "regime" in df.columns and df["regime"].notna().any():
        tasks.append(Task(module, "_plot_regime_breakdown", base))
    tasks += [Task(module, name, base) for name in _ANALYSIS_PARTS]
    tasks.append(Task(module, "_plot_loss_bleed_breakdown", base))  # last: its path feeds the summary
    dash_path = out_dir / f"{prefix}trade_analysis_dashboard.png"

    def finish(values: list) -> None:
        _print_trade_analysis_summary(df, stats_df, dash_path, stats_path, enriched_path, values[-1])

    return Plan(tasks, finish, result=dash_path)


def plot_trade_analysis(
    trades_df: pd.DataFrame,
    symbol: str,
    out_dir: Path | str,
    title_suffix: str = "",
) -> Path | None:
    """
    Save trade-level analysis charts and a CSV summary.
    Returns path to the main dashboard PNG, or None if no trades.
    (Drawn one chart at a time here; standard_charts.standard_plans runs the same tasks on several cores.)
    """
    plan = trade_analysis_plan(trades_df, symbol, out_dir, title_suffix)
    if plan is None:
        return None
    run_plans([plan], workers=1)
    return plan.result


def plot_symbol_breakdown(
    trades_df: pd.DataFrame,
    symbol: str,
    out_dir: Path | str,
    title_suffix: str = "",
) -> Path | None:
    """
    Per-symbol trade breakdown for multi-symbol (portfolio) runs: trade count,
    win rate, net PnL, and loss bleed (commission/spread/slippage/market) by symbol.

    No-op (returns None) for single-symbol runs — safe to call unconditionally
    from every save_*_outputs() call site alongside plot_trade_analysis().
    """
    if trades_df.empty or "symbol" not in trades_df.columns:
        return None
    if trades_df["symbol"].nunique() < 2:
        return None

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = enrich_trades(trades_df)
    if df.empty:
        return None

    slug = _slug(title_suffix)
    prefix = f"{symbol}_" + (f"{slug}_" if slug else "")
    title_bit = f" — {title_suffix}" if title_suffix else ""

    by_symbol = df.groupby("symbol", sort=False)
    counts = by_symbol.size().sort_values()
    win_rates = (by_symbol["is_win"].sum() / by_symbol.size() * 100).reindex(counts.index)
    net_pnl = by_symbol["pnl"].sum().reindex(counts.index)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"{symbol} — trades by symbol{title_bit}", fontsize=14, fontweight="bold")

    # 1) Trade count by symbol
    ax = axes[0, 0]
    bars = ax.barh(counts.index.astype(str), counts.values, color="#3498db", edgecolor="white")
    ax.set_title(f"Trade count by symbol ({int(counts.sum())} total)")
    ax.set_xlabel("Trades")
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {val}", va="center", fontsize=8)

    # 2) Win rate by symbol
    ax = axes[0, 1]
    bars = ax.barh(win_rates.index.astype(str), win_rates.values, color="#2980b9", edgecolor="white")
    ax.set_title("Win rate by symbol")
    ax.set_xlabel("Win rate (%)")
    ax.set_xlim(0, 100)
    for bar, val in zip(bars, win_rates.values):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {val:.1f}%", va="center", fontsize=8)

    # 3) Net PnL by symbol (green/red by sign)
    ax = axes[1, 0]
    colors = ["#27ae60" if v >= 0 else "#c0392b" for v in net_pnl.values]
    bars = ax.barh(net_pnl.index.astype(str), net_pnl.values, color=colors, edgecolor="white")
    ax.set_title("Net PnL by symbol")
    ax.set_xlabel("USD")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.margins(x=0.15)
    for bar, val in zip(bars, net_pnl.values):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f" ${val:,.0f}",
            va="center",
            fontsize=8,
            ha="left" if val >= 0 else "right",
        )

    # 4) Loss bleed by symbol (stacked horizontal: commission / spread / slippage / market)
    ax = axes[1, 1]
    losses = df[df["is_loss"]]
    if not losses.empty:
        by_sym_costs = (
            losses.groupby("symbol", sort=False)[
                ["commission_usd", "spread_cost_usd", "slippage_usd", "loss_market_usd"]
            ]
            .sum()
            .rename(
                columns={
                    "commission_usd": "Commission",
                    "spread_cost_usd": "Spread",
                    "slippage_usd": "Slippage",
                    "loss_market_usd": "Market / strategy",
                }
            )
            .reindex(counts.index)
            .fillna(0.0)
        )
        left = np.zeros(len(by_sym_costs))
        for lbl, color in _LOSS_BLEED_COLORS.items():
            if lbl not in by_sym_costs.columns:
                continue
            vals = by_sym_costs[lbl].to_numpy()
            ax.barh(by_sym_costs.index.astype(str), vals, left=left, color=color, label=lbl)
            left += vals
        ax.set_xlabel("USD (losing trades)")
        ax.set_title("Loss bleed by symbol")
        ax.legend(loc="lower right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No losing trades", ha="center", va="center", transform=ax.transAxes)

    plt.tight_layout()
    path = out_dir / f"{prefix}trades_by_symbol.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Symbol breakdown saved to {path}")
    return path


def _streak_lengths(flags: np.ndarray) -> tuple[list[int], list[int]]:
    """Return lengths of consecutive True (win) and False (loss) runs."""
    if len(flags) == 0:
        return [], []
    win_streaks: list[int] = []
    loss_streaks: list[int] = []
    run_len = 1
    for i in range(1, len(flags)):
        if flags[i] == flags[i - 1]:
            run_len += 1
        else:
            (win_streaks if flags[i - 1] else loss_streaks).append(run_len)
            run_len = 1
    (win_streaks if flags[-1] else loss_streaks).append(run_len)
    return win_streaks, loss_streaks


def _gaps_between_indices(indices: np.ndarray) -> list[int]:
    """Trades between consecutive events (1 = back-to-back)."""
    if len(indices) < 2:
        return []
    return [int(indices[i] - indices[i - 1]) for i in range(1, len(indices))]


def _loss_streak_details(df: pd.DataFrame) -> list[dict]:
    """For each run of consecutive non-winning trades, the $ lost and trade span."""
    ordered = df.sort_values("date").reset_index(drop=True)
    is_win = ordered["is_win"].to_numpy()
    pnl = ordered["pnl"].to_numpy()
    n = len(ordered)

    streaks: list[dict] = []
    i = 0
    while i < n:
        if is_win[i]:
            i += 1
            continue
        start = i
        dollars = 0.0
        while i < n and not is_win[i]:
            dollars += float(pnl[i])
            i += 1
        end = i - 1
        streaks.append(
            {
                "start_idx": start,
                "end_idx": end,
                "n_trades": end - start + 1,
                "dollars_lost": -dollars,
                "start_date": ordered["date"].iloc[start],
                "end_date": ordered["date"].iloc[end],
            }
        )
    return streaks


def _plot_win_clustering(
    df: pd.DataFrame,
    symbol: str,
    out_dir: Path,
    prefix: str,
    title_bit: str,
) -> None:
    """Simple charts: win/loss sequence, streaks, rolling WR, gaps between wins."""
    df = df.sort_values("date").reset_index(drop=True)
    n = len(df)
    is_win = df["is_win"].to_numpy()
    trade_idx = np.arange(1, n + 1)

    win_streaks, loss_streaks = _streak_lengths(is_win)
    win_positions = np.flatnonzero(is_win)
    gaps_between_wins = _gaps_between_indices(win_positions)

    window = max(5, min(30, n // 10))
    rolling_wr = (
        df["is_win"].astype(float).rolling(window=window, min_periods=1).mean() * 100.0
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"{symbol} win/loss clustering{title_bit}", fontsize=14, fontweight="bold")

    # 1) Win/loss strip over trade sequence
    ax = axes[0, 0]
    colors = np.where(is_win, "#27ae60", "#c0392b")
    ax.bar(trade_idx, np.ones(n), color=colors, width=1.0, edgecolor="none")
    ax.set_title("Trade sequence (green = win, red = loss)")
    ax.set_xlabel("Trade # (time order)")
    ax.set_yticks([])
    ax.set_xlim(0.5, n + 0.5)

    # 2) Streak length distributions
    ax = axes[0, 1]
    max_streak = max(
        [max(win_streaks, default=0), max(loss_streaks, default=0), 1]
    )
    bins = np.arange(1, max_streak + 2) - 0.5
    if win_streaks:
        ax.hist(
            win_streaks,
            bins=bins,
            alpha=0.7,
            color="#27ae60",
            label=f"Win streaks (n={len(win_streaks)})",
            edgecolor="white",
        )
    if loss_streaks:
        ax.hist(
            loss_streaks,
            bins=bins,
            alpha=0.7,
            color="#c0392b",
            label=f"Loss streaks (n={len(loss_streaks)})",
            edgecolor="white",
        )
    ax.set_title("How long do win/loss runs last?")
    ax.set_xlabel("Consecutive trades in a row")
    ax.set_ylabel("How often")
    ax.legend(fontsize=8)

    # 3) Rolling win rate — clusters show as sustained high/low patches
    ax = axes[1, 0]
    ax.plot(trade_idx, rolling_wr.values, color="#2980b9", linewidth=1.5)
    ax.axhline(50, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    overall = is_win.mean() * 100
    ax.axhline(overall, color="#8e44ad", linestyle=":", linewidth=1.5, label=f"Overall {overall:.1f}%")
    ax.fill_between(trade_idx, rolling_wr.values, 50, where=rolling_wr.values >= 50, alpha=0.15, color="#27ae60")
    ax.fill_between(trade_idx, rolling_wr.values, 50, where=rolling_wr.values < 50, alpha=0.15, color="#c0392b")
    ax.set_title(f"Rolling win rate ({window}-trade window)")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Win rate (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8)

    # 4) Gap between winners (1 = wins on consecutive trades → clustered)
    ax = axes[1, 1]
    if gaps_between_wins:
        gap_bins = np.arange(1, max(gaps_between_wins) + 2) - 0.5
        ax.hist(
            gaps_between_wins,
            bins=gap_bins,
            color="#27ae60",
            edgecolor="white",
            alpha=0.85,
        )
        clustered = sum(1 for g in gaps_between_wins if g <= 2)
        pct_cluster = clustered / len(gaps_between_wins) * 100
        ax.set_title(
            f"Trades between winners\n({pct_cluster:.0f}% gaps ≤ 2 trades → clustered)"
        )
    else:
        ax.text(0.5, 0.5, "Not enough wins", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Trades between winners")
    ax.set_xlabel("Trades since previous win")
    ax.set_ylabel("Count")

    plt.tight_layout()
    path = out_dir / f"{prefix}trade_win_clustering.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    max_w = max(win_streaks) if win_streaks else 0
    max_l = max(loss_streaks) if loss_streaks else 0
    avg_w = float(np.mean(win_streaks)) if win_streaks else 0.0
    print(f"\n--- Win clustering ---")
    print(f"  Longest win streak  : {max_w}")
    print(f"  Longest loss streak : {max_l}")
    print(f"  Avg win streak len  : {avg_w:.1f}")
    if gaps_between_wins:
        print(f"  Median gap between wins : {float(np.median(gaps_between_wins)):.0f} trades")
    print(f"  Chart saved: {path}")


def _plot_loss_streak_severity(
    df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str
) -> Path | None:
    """How bad does it get, in dollars, before a winning trade breaks the streak."""
    streaks = _loss_streak_details(df)
    if not streaks:
        return None

    dollars = [s["dollars_lost"] for s in streaks]
    lengths = [s["n_trades"] for s in streaks]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"{symbol} — how bad does it get before a win?{title_bit}", fontsize=14, fontweight="bold")

    # 1) Distribution of $ lost per losing streak
    ax = axes[0, 0]
    n_bins = min(20, max(5, len(dollars) // 3))
    ax.hist(dollars, bins=n_bins, color="#c0392b", edgecolor="white", alpha=0.85)
    median_loss = float(np.median(dollars))
    ax.axvline(median_loss, color="#8e44ad", linestyle=":", linewidth=1.5, label=f"Median ${median_loss:,.0f}")
    ax.set_title(f"$ lost per losing streak before next win (n={len(dollars)})")
    ax.set_xlabel("USD lost")
    ax.set_ylabel("How often")
    ax.legend(fontsize=8)

    # 2) Streak length vs $ severity — are long streaks also the costly ones?
    ax = axes[0, 1]
    ax.scatter(lengths, dollars, color="#c0392b", alpha=0.6, edgecolor="white")
    ax.set_title("Streak length vs $ severity")
    ax.set_xlabel("Consecutive losing trades")
    ax.set_ylabel("USD lost")

    # 3) Worst streaks ranked, with dates
    ax = axes[1, 0]
    worst = sorted(streaks, key=lambda s: -s["dollars_lost"])[:10][::-1]
    labels = [f"{s['start_date']:%Y-%m-%d} ({s['n_trades']}t)" for s in worst]
    vals = [s["dollars_lost"] for s in worst]
    bars = ax.barh(labels, vals, color="#c0392b", edgecolor="white")
    ax.set_title(f"Worst {len(worst)} losing streaks")
    ax.set_xlabel("USD lost")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" ${val:,.0f}", va="center", fontsize=7)

    # 4) Equity curve with losing streaks shaded
    ax = axes[1, 1]
    if "capital_after" in df.columns:
        ordered = df.sort_values("date").reset_index(drop=True)
        trade_n = np.arange(1, len(ordered) + 1)
        ax.plot(trade_n, ordered["capital_after"], color="#2980b9", linewidth=1.2)
        for s in streaks:
            ax.axvspan(s["start_idx"] + 0.5, s["end_idx"] + 1.5, color="#c0392b", alpha=0.15)
        ax.set_title("Equity curve (red = losing streaks)")
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Capital ($)")
    else:
        ax.text(0.5, 0.5, "No capital_after column", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Equity curve (red = losing streaks)")

    plt.tight_layout()
    path = out_dir / f"{prefix}loss_streak_severity.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    worst_streak = max(streaks, key=lambda s: s["dollars_lost"])
    print("\n--- Loss streak severity ---")
    print(f"  Losing streaks       : {len(streaks)}")
    print(
        f"  Worst streak         : ${worst_streak['dollars_lost']:,.2f} over "
        f"{worst_streak['n_trades']} trades "
        f"({worst_streak['start_date']:%Y-%m-%d} to {worst_streak['end_date']:%Y-%m-%d})"
    )
    print(f"  Median $ per streak  : ${median_loss:,.2f}")
    print(f"  Chart saved: {path}")

    return path


def _plot_seasonal_regime(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str) -> None:
    """Map every 3-month quarter the backtest spans against known market
    crashes/geopolitical shocks (market_events.py), showing
    whether performance differed during crisis quarters vs normal ones.
    """
    from core.analysis.market_events import label_quarter, quarter_bounds

    dates = pd.to_datetime(df["date"])
    start_year, start_q = dates.min().year, (dates.min().month - 1) // 3 + 1
    end_year, end_q = dates.max().year, (dates.max().month - 1) // 3 + 1

    quarters: list[tuple[int, int]] = []
    y, q = start_year, start_q
    while (y, q) <= (end_year, end_q):
        quarters.append((y, q))
        q += 1
        if q > 4:
            q = 1
            y += 1

    q_labels, event_labels, is_crisis, counts, win_rates, net_pnls = [], [], [], [], [], []
    for y, q in quarters:
        qstart, qend = quarter_bounds(y, q)
        label = label_quarter(y, q)
        mask = (dates.dt.date >= qstart) & (dates.dt.date <= qend)
        sub = df.loc[mask]
        q_labels.append(f"{y} Q{q}")
        event_labels.append(label)
        is_crisis.append(label != "Normal")
        counts.append(len(sub))
        win_rates.append(float(sub["is_win"].mean() * 100) if len(sub) else float("nan"))
        net_pnls.append(float(sub["pnl"].sum()) if len(sub) else 0.0)

    fig, axes = plt.subplots(2, 1, figsize=(max(14, len(quarters) * 0.55), 11))
    fig.suptitle(f"{symbol} — seasonal regime map (3-month intervals){title_bit}", fontsize=14, fontweight="bold")
    x = np.arange(len(quarters))
    bar_colors = ["#c0392b" if c else "#2980b9" for c in is_crisis]

    def _annotate_events(ax) -> None:
        # Fixed fraction of the axes height, not data coordinates, so labels
        # never collide with the title regardless of the y-range.
        for i, (crisis, name) in enumerate(zip(is_crisis, event_labels)):
            if not crisis:
                continue
            ax.annotate(
                name,
                xy=(i, 0.96),
                xycoords=("data", "axes fraction"),
                rotation=90,
                fontsize=6.5,
                ha="center",
                va="top",
                color="#c0392b",
            )

    ax = axes[0]
    ax.bar(x, net_pnls, color=bar_colors, edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(q_labels, fontsize=7, rotation=90)
    ax.set_ylabel("Net PnL ($)")
    ax.set_title("Net PnL by quarter (red = known crisis quarter, blue = normal)")
    ax.margins(y=0.15)
    _annotate_events(ax)

    ax = axes[1]
    ax.bar(x, counts, color=bar_colors, edgecolor="white", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(q_labels, fontsize=7, rotation=90)
    ax.set_ylabel("Trade count")
    ax2 = ax.twinx()
    ax2.plot(x, win_rates, color="#f39c12", marker="o", markersize=4, linewidth=1.5, label="Win rate (%)")
    ax2.set_ylabel("Win rate (%)")
    ax2.set_ylim(0, 100)
    ax.set_title("Trade count and win rate by quarter")
    ax2.legend(loc="upper right", fontsize=8)
    ax.margins(y=0.15)
    _annotate_events(ax)

    plt.tight_layout()
    path = out_dir / f"{prefix}seasonal_regime_map.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    n_crisis = sum(is_crisis)
    print(
        f"\n--- Seasonal regime map ---\n"
        f"  {n_crisis}/{len(quarters)} quarters overlap a known crash/geopolitical event\n"
        f"  Chart saved: {path}"
    )


def _plot_regime_comparison(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str) -> None:
    """Direct crisis-vs-normal performance summary: does the strategy do
    better or worse during known crash/geopolitical periods, at a glance.
    """
    from core.analysis.market_events import label_quarter

    dates = pd.to_datetime(df["date"])
    quarter_key = list(zip(dates.dt.year, (dates.dt.month - 1) // 3 + 1))
    is_crisis_trade = pd.Series(
        [label_quarter(y, q) != "Normal" for y, q in quarter_key], index=df.index
    )

    crisis = df.loc[is_crisis_trade]
    normal = df.loc[~is_crisis_trade]
    if crisis.empty or normal.empty:
        return

    groups = {"Crisis periods": crisis, "Normal periods": normal}
    group_colors = {"Crisis periods": "#c0392b", "Normal periods": "#2980b9"}
    names = list(groups.keys())

    trade_counts = [len(groups[n]) for n in names]
    win_rates = [float(groups[n]["is_win"].mean() * 100) for n in names]
    total_pnls = [float(groups[n]["pnl"].sum()) for n in names]
    avg_pnls = [float(groups[n]["pnl"].mean()) for n in names]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle(f"{symbol} — performance: crisis vs normal periods{title_bit}", fontsize=14, fontweight="bold")
    bar_colors = [group_colors[n] for n in names]

    ax = axes[0, 0]
    ax.bar(names, trade_counts, color=bar_colors, edgecolor="white")
    ax.set_title(f"Trade count ({sum(trade_counts)} total)")
    ax.set_ylabel("Trades")
    for i, v in enumerate(trade_counts):
        ax.text(i, v, f" {v}", ha="center", va="bottom", fontsize=9)

    ax = axes[0, 1]
    ax.bar(names, win_rates, color=bar_colors, edgecolor="white")
    ax.set_title("Win rate")
    ax.set_ylabel("Win rate (%)")
    ax.set_ylim(0, 100)
    for i, v in enumerate(win_rates):
        ax.text(i, v, f" {v:.1f}%", ha="center", va="bottom", fontsize=9)

    ax = axes[1, 0]
    colors = ["#27ae60" if v >= 0 else "#c0392b" for v in total_pnls]
    ax.bar(names, total_pnls, color=colors, edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Total PnL")
    ax.set_ylabel("USD")
    for i, v in enumerate(total_pnls):
        ax.text(i, v, f" ${v:,.0f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)

    ax = axes[1, 1]
    colors = ["#27ae60" if v >= 0 else "#c0392b" for v in avg_pnls]
    ax.bar(names, avg_pnls, color=colors, edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Avg PnL per trade")
    ax.set_ylabel("USD / trade")
    for i, v in enumerate(avg_pnls):
        ax.text(i, v, f" ${v:,.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)

    plt.tight_layout()
    path = out_dir / f"{prefix}regime_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(
        f"\n--- Crisis vs normal ---\n"
        f"  Crisis : {trade_counts[0]:4d} trades | WR {win_rates[0]:5.1f}% | "
        f"Total ${total_pnls[0]:,.2f} | Avg ${avg_pnls[0]:,.2f}/trade\n"
        f"  Normal : {trade_counts[1]:4d} trades | WR {win_rates[1]:5.1f}% | "
        f"Total ${total_pnls[1]:,.2f} | Avg ${avg_pnls[1]:,.2f}/trade\n"
        f"  Chart saved: {path}"
    )


def _plot_risk_metrics_scorecard(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str) -> None:
    """Sortino/Calmar/max-drawdown/Ulcer/skew/kurtosis/VaR/CVaR for the full
    trade history, as a scorecard -- these already land in summary.csv (see
    core/metrics/metrics.py) but had no image, only numbers, until 2026-09-11.
    Full-period only (not regime-split, see _plot_risk_metrics_by_regime for
    that): every metric here is safe to compute on the real, contiguous
    equity curve, unlike a regime subset where drawdown-based metrics would
    be measuring an artificial stitched-together curve."""
    if "capital_after" not in df.columns or df.empty:
        return
    from core.config.config_loader import get_trading_params
    from core.metrics.metrics import compute_all_metrics

    initial_capital = float(get_trading_params().get("initial_capital", 10000.0))
    m = compute_all_metrics(df, initial_capital)
    if not m:
        return

    cards = [
        ("Sortino Ratio", m["sortino_ratio"], "{:.2f}", "downside risk only"),
        ("Calmar Ratio", m["calmar_ratio"], "{:.2f}", "return / max drawdown"),
        ("Max Drawdown", m["max_drawdown_pct"], "{:.1%}", "peak-to-trough"),
        ("Max DD Duration", m["max_drawdown_duration_days"], "{:.0f} days", "longest time underwater"),
        ("Ulcer Index", m["ulcer_index"], "{:.2f}", "depth + duration combined"),
        ("Skewness", m["skewness"], "{:.2f}", "+ = fat right tail"),
        ("Excess Kurtosis", m["excess_kurtosis"], "{:.2f}", "+ = fatter tails than normal"),
        ("Value at Risk 95%", m["value_at_risk_95"], "{:.1%}", "loss at 5th percentile"),
        ("Conditional VaR 95%", m["conditional_value_at_risk_95"], "{:.1%}", "avg loss in worst 5%"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13, 8))
    fig.suptitle(f"{symbol} — risk metrics scorecard{title_bit}", fontsize=14, fontweight="bold")
    for ax, (label, value, fmt, caption) in zip(axes.flat, cards):
        ax.axis("off")
        ax.add_patch(plt.Rectangle((0.03, 0.05), 0.94, 0.9, transform=ax.transAxes,
                                    facecolor="#f4f6f7", edgecolor="#bdc3c7", linewidth=1))
        ax.text(0.5, 0.72, label, ha="center", va="center", fontsize=10.5, transform=ax.transAxes)
        ax.text(0.5, 0.45, fmt.format(value), ha="center", va="center", fontsize=18,
                fontweight="bold", color="#2c3e50", transform=ax.transAxes)
        ax.text(0.5, 0.18, caption, ha="center", va="center", fontsize=8, color="#7f8c8d",
                style="italic", transform=ax.transAxes)
    plt.tight_layout()
    path = out_dir / f"{prefix}risk_metrics_scorecard.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(
        f"\n--- Risk metrics scorecard ---\n"
        f"  Sortino {m['sortino_ratio']:.2f} | Calmar {m['calmar_ratio']:.2f} | "
        f"Max DD {m['max_drawdown_pct']:.1%} ({m['max_drawdown_duration_days']:.0f}d) | "
        f"Ulcer {m['ulcer_index']:.2f} | Skew {m['skewness']:.2f} | "
        f"CVaR95 {m['conditional_value_at_risk_95']:.1%}\n"
        f"  Chart saved: {path}"
    )


def _plot_risk_metrics_by_regime(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str) -> None:
    """Distribution-based risk metrics (Sortino, profit factor, skew,
    kurtosis, VaR, CVaR) split by known crisis quarter vs normal, same
    crisis tagging as _plot_regime_comparison. Deliberately excludes
    Calmar/Ulcer/drawdown-duration here -- those depend on chaining trades
    in their real time order, and a crisis-only subset is non-contiguous
    (it skips every normal-period trade in between), so a "drawdown" of that
    stitched-together curve wouldn't mean what it looks like it means. The
    metrics kept here are plain statistics on each subset's return
    distribution, valid regardless of trade order."""
    if "capital_after" not in df.columns or df.empty:
        return
    from core.config.config_loader import get_trading_params
    from core.metrics.metrics import compute_all_metrics
    from core.analysis.market_events import label_quarter

    dates = pd.to_datetime(df["date"])
    quarter_key = list(zip(dates.dt.year, (dates.dt.month - 1) // 3 + 1))
    is_crisis_trade = pd.Series(
        [label_quarter(y, q) != "Normal" for y, q in quarter_key], index=df.index
    )
    crisis = df.loc[is_crisis_trade]
    normal = df.loc[~is_crisis_trade]
    if len(crisis) < _MIN_REGIME_TRADES or len(normal) < _MIN_REGIME_TRADES:
        print(
            f"\n--- Risk metrics: crisis vs normal ---\n"
            f"  Skipped: crisis={len(crisis)} normal={len(normal)} trades, need at least "
            f"{_MIN_REGIME_TRADES} in each -- VaR/CVaR/skew/kurtosis are meaningless noise "
            f"on a handful of trades."
        )
        return

    initial_capital = float(get_trading_params().get("initial_capital", 10000.0))
    m_crisis = compute_all_metrics(crisis, initial_capital)
    m_normal = compute_all_metrics(normal, initial_capital)
    if not m_crisis or not m_normal:
        return

    panels = [
        ("sortino_ratio", "Sortino Ratio (downside risk only)", "{:.2f}"),
        ("profit_factor", "Profit Factor", "{:.2f}"),
        ("skewness", "Return Skewness (+ = fat right tail)", "{:.2f}"),
        ("excess_kurtosis", "Excess Kurtosis (+ = fatter tails)", "{:.2f}"),
        ("value_at_risk_95", "95% VaR -- loss at 5th percentile", "{:.1%}"),
        ("conditional_value_at_risk_95", "95% CVaR -- avg loss in worst 5%", "{:.1%}"),
    ]
    names = ["Crisis periods", "Normal periods"]
    colors = ["#c0392b", "#2980b9"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(f"{symbol} — risk metrics: crisis vs normal periods{title_bit}", fontsize=14, fontweight="bold")
    for ax, (col, title, fmt) in zip(axes.flat, panels):
        raw = [m_crisis[col], m_normal[col]]
        values, labels = _finite_bar(raw, fmt)
        bars = ax.bar(names, values, color=colors, edgecolor="white")
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.grid(alpha=0.3, axis="y")
        for bar, label in zip(bars, labels):
            ax.annotate(label, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom" if bar.get_height() >= 0 else "top", fontsize=9)
    plt.tight_layout()
    path = out_dir / f"{prefix}risk_metrics_by_regime.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(
        f"\n--- Risk metrics: crisis vs normal ---\n"
        f"  Crisis : Sortino {m_crisis['sortino_ratio']:.2f} | PF {m_crisis['profit_factor']:.2f} | "
        f"CVaR95 {m_crisis['conditional_value_at_risk_95']:.1%}\n"
        f"  Normal : Sortino {m_normal['sortino_ratio']:.2f} | PF {m_normal['profit_factor']:.2f} | "
        f"CVaR95 {m_normal['conditional_value_at_risk_95']:.1%}\n"
        f"  Chart saved: {path}"
    )


def _plot_risk_metrics_over_time(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str) -> None:
    """All 9 metrics recomputed on a trailing rolling window of trades and
    plotted against time, so a single end-of-run number (see
    _plot_risk_metrics_scorecard) doesn't hide whether the strategy's risk
    profile was stable or drifted/blew up partway through. Unlike
    _plot_risk_metrics_by_regime, every window here is a real contiguous
    chronological slice, so Calmar/Ulcer/drawdown-duration are valid too
    -- nothing needs to be excluded. Known crisis periods are shaded so
    regime shifts are visible directly on the time axis instead of a
    separate crisis-vs-normal chart."""
    if "capital_after" not in df.columns or df.empty:
        return
    from core.config.config_loader import get_trading_params
    from core.metrics.metrics import compute_all_metrics
    from core.analysis.market_events import events_overlapping

    n = len(df)
    window = max(10, min(30, n // 3))
    if n < window + 5:
        print(f"\n--- Risk metrics over time ---\n  Skipped: only {n} trades, need at least {window + 5} "
              f"for a {window}-trade rolling window.")
        return

    initial_capital = float(get_trading_params().get("initial_capital", 10000.0))
    df_sorted = df.sort_values("date").reset_index(drop=True)

    dates, rows = [], []
    for end in range(window, n + 1):
        sub = df_sorted.iloc[end - window:end]
        m = compute_all_metrics(sub, initial_capital)
        if not m:
            continue
        dates.append(sub["date"].iloc[-1])
        rows.append(m)
    if not rows:
        return
    ts = pd.DataFrame(rows, index=pd.to_datetime(dates))

    panels = [
        ("sortino_ratio", "Sortino Ratio", "#2980b9", "{:.2f}"),
        ("calmar_ratio", "Calmar Ratio", "#8e44ad", "{:.2f}"),
        ("max_drawdown_pct", "Max Drawdown (window)", "#c0392b", "{:.1%}"),
        ("max_drawdown_duration_days", "Max DD Duration (days)", "#e67e22", "{:.0f}"),
        ("ulcer_index", "Ulcer Index", "#16a085", "{:.2f}"),
        ("skewness", "Skewness", "#2c3e50", "{:.2f}"),
        ("excess_kurtosis", "Excess Kurtosis", "#7f8c8d", "{:.2f}"),
        ("value_at_risk_95", "95% VaR", "#d35400", "{:.1%}"),
        ("conditional_value_at_risk_95", "95% CVaR", "#e74c3c", "{:.1%}"),
    ]
    events = events_overlapping(ts.index.min().date(), ts.index.max().date())

    fig, axes = plt.subplots(3, 3, figsize=(17, 11))
    fig.suptitle(
        f"{symbol} — risk metrics over time (trailing {window}-trade window){title_bit}",
        fontsize=14, fontweight="bold",
    )
    for ax, (col, title, color, fmt) in zip(axes.flat, panels):
        for e in events:
            ax.axvspan(max(e.start, ts.index.min().date()), min(e.end, ts.index.max().date()),
                       color="#c0392b", alpha=0.08, linewidth=0)
        ax.plot(ts.index, ts[col], color=color, linewidth=1.5)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30, labelsize=7)
        ax.yaxis.set_major_formatter(lambda v, _, fmt=fmt: fmt.format(v))
    plt.tight_layout()
    path = out_dir / f"{prefix}risk_metrics_over_time.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(
        f"\n--- Risk metrics over time (trailing {window}-trade window, {len(ts)} points) ---\n"
        f"  Shaded bands = known crisis periods overlapping the run ({len(events)} found)\n"
        f"  Chart saved: {path}"
    )


def _plot_regime_breakdown(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{symbol} by regime{title_bit}", fontsize=12)

    for ax, col, title in zip(
        axes,
        ["exit_reason", "exit_group"],
        ["Exit reason by regime", "Stop vs time exit by regime"],
    ):
        cross = pd.crosstab(df["regime"], df[col])
        cross.plot(kind="bar", ax=ax, stacked=True, colormap="tab20", edgecolor="white")
        ax.set_title(title)
        ax.set_xlabel("Regime")
        ax.set_ylabel("Trades")
        ax.legend(title=col, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()
    path = out_dir / f"{prefix}trade_analysis_by_regime.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Regime breakdown saved to {path}")


def _plot_trade_distributions(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str) -> None:
    """Create a supplementary dashboard with PnL, boxplots, duration vs PnL, and weekday counts."""
    df = df.sort_values("date").reset_index(drop=True)
    out_dir = Path(out_dir)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"{symbol} trade distributions{title_bit}", fontsize=14, fontweight="bold")

    # 1) Cumulative PnL per trade
    ax = axes[0, 0]
    cum_pnl = df["pnl"].cumsum()
    ax.plot(np.arange(1, len(cum_pnl) + 1), cum_pnl, color="#2c3e50", linewidth=1.5)
    ax.set_title("Cumulative PnL (per trade)")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative PnL ($)")
    ax.grid(alpha=0.25)

    # 2) Boxplot of PnL by exit reason (show distribution and outliers)
    ax = axes[0, 1]
    if "exit_reason" in df.columns and not df["exit_reason"].isna().all():
        groups = [grp["pnl"].values for _, grp in df.groupby("exit_reason")]
        labels = [str(k) for k, _ in df.groupby("exit_reason")]
        ax.boxplot(groups, labels=labels, vert=False, patch_artist=True)
        ax.set_title("PnL by exit reason (boxplot)")
        ax.set_xlabel("PnL ($)")
    else:
        ax.text(0.5, 0.5, "No exit_reason data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("PnL by exit reason")

    # 3) Duration vs PnL scatter (color by win/loss)
    ax = axes[1, 0]
    if "duration_hours" in df.columns and not df["duration_hours"].isna().all():
        wins = df[df["is_win"]]
        losses = df[df["is_loss"]]
        ax.scatter(wins["duration_hours"], wins["pnl"], color="#27ae60", alpha=0.7, label="Winners", s=30)
        ax.scatter(losses["duration_hours"], losses["pnl"], color="#c0392b", alpha=0.7, label="Losers", s=30)
        ax.set_xlabel("Duration (hours)")
        ax.set_ylabel("PnL ($)")
        ax.set_title("Duration vs PnL")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    else:
        ax.text(0.5, 0.5, "No duration data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Duration vs PnL")

    # 4) Trades by weekday
    ax = axes[1, 1]
    try:
        days = df["date"].dt.day_name()
        counts = days.value_counts().reindex(
            ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], fill_value=0
        )
        counts.plot(kind="bar", ax=ax, color="#5dade2", edgecolor="white")
        ax.set_title("Trades by weekday")
        ax.set_xlabel("")
        ax.set_ylabel("Trades")
        ax.tick_params(axis="x", rotation=45)
    except Exception:
        ax.text(0.5, 0.5, "Cannot compute weekday counts", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Trades by weekday")

    plt.tight_layout()
    path = out_dir / f"{prefix}trade_distributions.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Trade distributions saved to {path}")


def _loss_bleed_totals(losses: pd.DataFrame) -> dict[str, float]:
    return {
        "Commission": float(losses["commission_usd"].sum()),
        "Spread": float(losses["spread_cost_usd"].sum()),
        "Slippage": float(losses["slippage_usd"].sum()),
        "Market / strategy": float(losses["loss_market_usd"].sum()),
    }


def _stacked_bar_labels(ax, bars, values: list[float], total: float) -> None:
    for bar, val in zip(bars, values):
        if val <= 0 or total <= 0:
            continue
        pct = val / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_y() + bar.get_height() / 2,
            f"${val:,.0f}\n({pct:.1f}%)",
            ha="center",
            va="center",
            fontsize=9,
            color="white",
            fontweight="bold",
        )


def _plot_loss_bleed_breakdown(
    df: pd.DataFrame,
    symbol: str,
    out_dir: Path,
    prefix: str,
    title_bit: str,
) -> Path | None:
    """
    Separate chart: where losing trades bleed — commission vs spread vs slippage vs market.
    Spread = half bid-ask width paid on entry + half on exit (from tick data at fills).
    """
    losses = df[df["is_loss"]].copy()
    if losses.empty:
        return None

    totals = _loss_bleed_totals(losses)
    total_loss = float(losses["loss_total_usd"].sum())
    if total_loss <= 0:
        return None

    labels = list(_LOSS_BLEED_COLORS.keys())
    values = [totals[k] for k in labels]
    colors = [_LOSS_BLEED_COLORS[k] for k in labels]
    n_loss = len(losses)
    avg_values = [v / n_loss for v in values]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"{symbol} — loss bleed: commission vs spread{title_bit}",
        fontsize=14,
        fontweight="bold",
    )

    # 1) Total loss decomposition (stacked bar)
    ax = axes[0, 0]
    bottom = 0.0
    for label, val, color in zip(labels, values, colors):
        bar = ax.bar(["Total losing trades"], val, bottom=bottom, color=color, label=label, width=0.45)
        _stacked_bar_labels(ax, bar, [val], total_loss)
        bottom += val
    ax.set_ylabel("USD lost")
    ax.set_title(f"All losses (${total_loss:,.0f} across {n_loss} trades)")
    ax.legend(loc="upper right", fontsize=8)

    # 2) Average per losing trade
    ax = axes[0, 1]
    avg_total = sum(avg_values)
    bars = ax.bar(labels, avg_values, color=colors, edgecolor="white")
    ax.set_title(f"Avg loss per losing trade (${avg_total:,.2f})")
    ax.set_ylabel("USD / trade")
    ax.tick_params(axis="x", rotation=25)
    for bar, val in zip(bars, avg_values):
        if avg_total <= 0:
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"${val:,.2f}\n({val / avg_total * 100:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # 3) By exit reason (stacked horizontal)
    ax = axes[1, 0]
    by_exit = (
        losses.groupby("exit_reason", sort=False)[
            ["commission_usd", "spread_cost_usd", "slippage_usd", "loss_market_usd"]
        ]
        .sum()
        .rename(
            columns={
                "commission_usd": "Commission",
                "spread_cost_usd": "Spread",
                "slippage_usd": "Slippage",
                "loss_market_usd": "Market / strategy",
            }
        )
    )
    if not by_exit.empty:
        by_exit = by_exit.loc[by_exit.sum(axis=1).sort_values().index]
        left = np.zeros(len(by_exit))
        for label, color in _LOSS_BLEED_COLORS.items():
            if label not in by_exit.columns:
                continue
            vals = by_exit[label].to_numpy()
            ax.barh(by_exit.index.astype(str), vals, left=left, color=color, label=label)
            left += vals
        ax.set_xlabel("USD lost")
        ax.set_title("Loss bleed by exit reason")
        ax.legend(loc="lower right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No exit reason data", ha="center", va="center", transform=ax.transAxes)

    # 4) Cumulative commission vs spread (all trades — cost drag over time)
    ax = axes[1, 1]
    ordered = df.sort_values("date").reset_index(drop=True)
    trade_n = np.arange(1, len(ordered) + 1)
    cum_comm = ordered["commission_usd"].cumsum()
    cum_spread = ordered["spread_cost_usd"].cumsum()
    cum_slip = ordered["slippage_usd"].cumsum()
    ax.plot(trade_n, cum_comm, color=_LOSS_BLEED_COLORS["Commission"], linewidth=2, label="Cumulative commission")
    ax.plot(trade_n, cum_spread, color=_LOSS_BLEED_COLORS["Spread"], linewidth=2, label="Cumulative spread")
    ax.plot(trade_n, cum_slip, color=_LOSS_BLEED_COLORS["Slippage"], linewidth=1.5, linestyle="--", label="Cumulative slippage")
    ax.set_xlabel("Trade # (time order)")
    ax.set_ylabel("Cumulative cost (USD)")
    ax.set_title("Running broker costs (all filled trades)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    note = (
        "Spread width = Ask − Bid at each fill tick (from tick data).\n"
        "Spread cost = half width on entry + half on exit (one full spread per round trip). "
        "Commission = commission_per_lot_usd × lot_size."
    )
    fig.text(0.5, 0.01, note, ha="center", fontsize=9, color="#555555")

    plt.tight_layout(rect=(0, 0.04, 1, 0.96))
    path = out_dir / f"{prefix}loss_bleed_commission_spread.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    comm_pct = totals["Commission"] / total_loss * 100
    spread_pct = totals["Spread"] / total_loss * 100
    print(f"\n--- Loss bleed (commission vs spread) ---")
    print(f"  Total loss on losers     : ${total_loss:,.2f} ({n_loss} trades)")
    print(f"  Commission               : ${totals['Commission']:,.2f} ({comm_pct:.1f}% of losses)")
    print(f"  Spread (bid-ask crossing) : ${totals['Spread']:,.2f} ({spread_pct:.1f}% of losses)")
    print(f"  Slippage                 : ${totals['Slippage']:,.2f}")
    print(f"  Market / strategy        : ${totals['Market / strategy']:,.2f}")
    print(f"  Chart saved: {path}")
    return path


def _print_trade_analysis_summary(
    df: pd.DataFrame,
    stats_df: pd.DataFrame,
    dash_path: Path,
    stats_path: Path,
    enriched_path: Path,
    bleed_path: Path | None = None,
) -> None:
    total = len(df)
    wins = df[df["is_win"]]
    stopped_pct = (df["exit_group"] == "Stopped (SL / BE / TP / margin)").sum() / total * 100
    forced_pct = (df["exit_group"] == "Forced time exit").sum() / total * 100

    print("\n--- Trade-level analysis ---")
    print(f"  Stopped before time exit : {stopped_pct:.1f}%")
    print(f"  Forced time exit        : {forced_pct:.1f}%")
    if not wins.empty and wins["duration_hours"].notna().any():
        print(
            f"  Winners: n={len(wins)} | avg duration {wins['duration_hours'].mean():.1f}h "
            f"| avg PnL ${wins['pnl'].mean():,.2f} | total ${wins['pnl'].sum():,.2f}"
        )
    losses = df[df["is_loss"]]
    if not losses.empty and losses["duration_hours"].notna().any():
        print(
            f"  Losers:  n={len(losses)} | avg duration {losses['duration_hours'].mean():.1f}h "
            f"| avg PnL ${losses['pnl'].mean():,.2f} | total ${losses['pnl'].sum():,.2f}"
        )
    print(f"  Dashboard : {dash_path}")
    print(f"  Stats CSV : {stats_path}")
    print(f"  Enriched  : {enriched_path}")
    if bleed_path is not None:
        print(f"  Loss bleed: {bleed_path}")
