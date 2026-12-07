"""Monthly profit charts and drawdown-recovery statistics (profit made + time taken to recover).

Two questions this module answers, for any trades dataframe (single symbol or portfolio):
  - How much do we make in a month? The average for each calendar month (all Januaries, all
    Februaries, ...) and the profit of every single month across the data set, with the average.
  - When we are in a drawdown, how much profit does it take to climb out, and how long does
    that take (calendar days and trades)? Averages, medians, spread, and how both change with
    drawdown depth.

Months with no trades inside the data span count as $0 months (a quiet month is a real
outcome, leaving it out would overstate the average). Drawdown episodes come from
drawdown_recovery._drawdown_episodes, so they are the same episodes the existing
drawdown charts show. Averages of recovery time use fully recovered episodes only; an episode
still open at the end of the data is reported separately, never averaged in.
"""

from __future__ import annotations

from pathlib import Path

from core.reporting import mpl_setup  # noqa: F401  (sets Agg + fast PNG before pyplot)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.reporting.drawdown_recovery import _drawdown_episodes, _prep, _slug

_MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_GREEN, _RED, _GREY, _BLUE, _DARK = "#27ae60", "#c0392b", "#95a5a6", "#2980b9", "#2c3e50"
_MAX_LABELED_MONTHS = 30


def _compact(v: float) -> str:
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if a >= 1e3:
        return f"{v / 1e3:.0f}k"
    return f"{v:.0f}"


# --------------------------------------------------------------------------- monthly


def monthly_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar month from the first to the last trade (empty months = $0, 0 trades)."""
    months = df["date"].dt.to_period("M")
    profit = df["pnl"].groupby(months).sum()
    trades = df["pnl"].groupby(months).size()
    full = pd.period_range(months.min(), months.max(), freq="M")
    out = pd.DataFrame({
        "month": full.astype(str),
        "year": full.year,
        "month_num": full.month,
        "profit_usd": profit.reindex(full, fill_value=0.0).to_numpy(),
        "trades": trades.reindex(full, fill_value=0).to_numpy(),
    })
    return out


def calendar_month_summary(monthly: pd.DataFrame) -> pd.DataFrame:
    """Average profit for each of the 12 calendar months over the years the data span covers it."""
    rows = []
    for m in range(1, 13):
        vals = monthly.loc[monthly["month_num"] == m, "profit_usd"]
        rows.append({
            "month_num": m,
            "month": _MONTH_NAMES[m - 1],
            "n_months": int(len(vals)),
            "avg_profit_usd": float(vals.mean()) if len(vals) else float("nan"),
            "median_profit_usd": float(vals.median()) if len(vals) else float("nan"),
            "total_profit_usd": float(vals.sum()),
            "profitable_months": int((vals > 0).sum()),
        })
    return pd.DataFrame(rows)


def plot_monthly_profit(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str):
    monthly = monthly_table(df)
    by_cal = calendar_month_summary(monthly)
    profit = monthly["profit_usd"].to_numpy()
    avg_all, med_all = float(profit.mean()), float(np.median(profit))
    pct_green = float((profit > 0).mean() * 100.0)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle(
        f"{symbol} — average profit per month & profit of every month{title_bit}\n"
        f"{len(monthly)} months | average \\${avg_all:,.0f}/month | median \\${med_all:,.0f} | "
        f"{pct_green:.0f}% of months profitable",
        fontsize=13, fontweight="bold",
    )

    # (0,0) average profit for each calendar month
    ax = axes[0, 0]
    vals = by_cal["avg_profit_usd"].fillna(0.0).to_numpy()
    ax.bar(by_cal["month"], vals, color=[_GREEN if v >= 0 else _RED for v in vals], edgecolor="white")
    ax.axhline(avg_all, color=_DARK, linestyle="--", linewidth=1.2, label=f"Average of all months ${avg_all:,.0f}")
    ax.axhline(0, color="black", linewidth=0.8)
    for i, (v, n) in enumerate(zip(vals, by_cal["n_months"])):
        ax.text(i, v, f"n={n}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    ax.set_title("Average profit by calendar month (n = how many of that month are in the data)")
    ax.set_ylabel("Average profit ($)")
    ax.legend(fontsize=8)

    # (0,1) profit of every month across the data set
    ax = axes[0, 1]
    x = np.arange(len(monthly))
    ax.bar(x, profit, color=[_GREEN if v >= 0 else _RED for v in profit], edgecolor="white", width=0.85)
    ax.axhline(avg_all, color=_DARK, linestyle="--", linewidth=1.2, label=f"Average ${avg_all:,.0f}")
    ax.axhline(med_all, color=_BLUE, linestyle=":", linewidth=1.2, label=f"Median ${med_all:,.0f}")
    ax.axhline(0, color="black", linewidth=0.8)
    step = int(np.ceil(len(monthly) / _MAX_LABELED_MONTHS))
    ax.set_xticks(x[::step])
    ax.set_xticklabels(monthly["month"].to_numpy()[::step], rotation=90, fontsize=7)
    ax.set_title("Profit of every month across the data set")
    ax.set_ylabel("Profit ($)")
    ax.legend(fontsize=8)

    # (1,0) year x month heatmap
    ax = axes[1, 0]
    years = sorted(monthly["year"].unique())
    grid = np.full((len(years), 12), np.nan)
    for y, m, v in zip(monthly["year"], monthly["month_num"], monthly["profit_usd"]):
        grid[years.index(y), m - 1] = v
    bound = float(np.nanmax(np.abs(grid))) or 1.0
    im = ax.imshow(grid, cmap="RdYlGn", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(range(12))
    ax.set_xticklabels(_MONTH_NAMES)
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels([str(y) for y in years])
    for yi in range(len(years)):
        for mi in range(12):
            if not np.isnan(grid[yi, mi]):
                ax.text(mi, yi, _compact(grid[yi, mi]), ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Profit ($)", fraction=0.04)
    ax.set_title("Monthly profit by year (blank = outside the data)")

    # (1,1) distribution of monthly profit
    ax = axes[1, 1]
    bins = min(30, max(5, len(profit) // 2))
    ax.hist(profit, bins=bins, color=_BLUE, edgecolor="white", alpha=0.85)
    ax.axvline(avg_all, color=_DARK, linestyle="--", linewidth=1.2, label=f"Average ${avg_all:,.0f}")
    ax.axvline(med_all, color=_BLUE, linestyle=":", linewidth=1.2, label=f"Median ${med_all:,.0f}")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"How monthly profit is spread (best \\${profit.max():,.0f}, worst \\${profit.min():,.0f})")
    ax.set_xlabel("Monthly profit ($)")
    ax.set_ylabel("Number of months")
    ax.legend(fontsize=8)

    axes[0, 0].margins(y=0.12)
    plt.tight_layout()
    path = out_dir / f"{prefix}monthly_profit.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    monthly.to_csv(out_dir / f"{prefix}monthly_profit.csv", index=False)
    by_cal.to_csv(out_dir / f"{prefix}monthly_profit_by_calendar_month.csv", index=False)

    print("\n--- Monthly profit ---")
    print(f"  {len(monthly)} months | average ${avg_all:,.0f} | median ${med_all:,.0f} | {pct_green:.0f}% profitable")
    print(f"  Chart saved: {path}")
    return path


# --------------------------------------------------------------------------- recovery


_RECOVERY_COLUMNS = [
    "peak_date", "trough_date", "recovery_date", "recovered", "depth_usd", "depth_pct", "recovery_profit_usd",
    "trades_to_trough", "trades_to_recover", "days_peak_to_trough", "days_to_recover", "days_underwater",
    "days_open_so_far",
]


def recovery_table(df: pd.DataFrame) -> pd.DataFrame:
    """Every drawdown episode with depth, profit made climbing out and the time it took."""
    dates = df["date"]
    last_date = dates.iloc[-1]
    rows = []
    for ep in _drawdown_episodes(df["equity"].to_numpy(), dates):
        trough_date = dates.iloc[ep["trough_idx"]]
        if ep["recovered"]:
            recovery_date = dates.iloc[ep["recovery_idx"]]
            days_to_recover = (recovery_date - trough_date).total_seconds() / 86400.0
            days_underwater = (recovery_date - ep["peak_date"]).total_seconds() / 86400.0
        else:
            recovery_date = pd.NaT
            days_to_recover = float("nan")
            days_underwater = float("nan")
        rows.append({
            "peak_date": ep["peak_date"],
            "trough_date": trough_date,
            "recovery_date": recovery_date,
            "recovered": ep["recovered"],
            "depth_usd": ep["depth_usd"],
            "depth_pct": ep["depth_pct"],
            "recovery_profit_usd": ep["profit_after_trough"],
            "trades_to_trough": ep["trades_to_trough"],
            "trades_to_recover": ep["trades_to_recover"] if ep["recovered"] else float("nan"),
            "days_peak_to_trough": (trough_date - ep["peak_date"]).total_seconds() / 86400.0,
            "days_to_recover": days_to_recover,
            "days_underwater": days_underwater,
            "days_open_so_far": float("nan") if ep["recovered"] else (last_date - trough_date).total_seconds() / 86400.0,
        })
    return pd.DataFrame(rows, columns=_RECOVERY_COLUMNS)


def recovery_summary(table: pd.DataFrame) -> dict:
    rec = table[table["recovered"]]
    still_open = table[~table["recovered"]]
    nan = float("nan")
    return {
        "episodes": int(len(table)),
        "recovered": int(len(rec)),
        "still_open": int(len(still_open)),
        "avg_depth_usd": float(rec["depth_usd"].mean()) if len(rec) else nan,
        "avg_recovery_profit_usd": float(rec["recovery_profit_usd"].mean()) if len(rec) else nan,
        "median_recovery_profit_usd": float(rec["recovery_profit_usd"].median()) if len(rec) else nan,
        "avg_days_to_recover": float(rec["days_to_recover"].mean()) if len(rec) else nan,
        "median_days_to_recover": float(rec["days_to_recover"].median()) if len(rec) else nan,
        "longest_days_to_recover": float(rec["days_to_recover"].max()) if len(rec) else nan,
        "avg_trades_to_recover": float(rec["trades_to_recover"].mean()) if len(rec) else nan,
        "avg_days_underwater": float(rec["days_underwater"].mean()) if len(rec) else nan,
    }


def _depth_buckets(rec: pd.DataFrame, n_buckets: int = 4):
    """Quartile-by-depth bucket label per recovered episode, or None when too few to split."""
    if len(rec) < n_buckets * 2 or rec["depth_usd"].nunique() < n_buckets:
        return None
    try:
        cats = pd.qcut(rec["depth_usd"], n_buckets, duplicates="drop")
    except ValueError:
        return None
    labels = {iv: f"${iv.left:,.0f}–${iv.right:,.0f}" for iv in cats.cat.categories}
    return cats.map(labels).astype(str), [labels[iv] for iv in cats.cat.categories]


def _no_data(ax, title: str, msg: str) -> None:
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title)


def plot_recovery_stats(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str):
    table = recovery_table(df)
    summ = recovery_summary(table)
    rec = table[table["recovered"]].reset_index(drop=True)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    head = f"{summ['episodes']} drawdowns: {summ['recovered']} recovered, {summ['still_open']} still open"
    if summ["recovered"]:
        head += (f" | avg recovery profit ${summ['avg_recovery_profit_usd']:,.0f}"
                 f" | avg time to recover {summ['avg_days_to_recover']:.1f} days"
                 f" ({summ['avg_trades_to_recover']:.1f} trades)")
    fig.suptitle(f"{symbol} — drawdown recovery: profit & time{title_bit}\n{head}", fontsize=13, fontweight="bold")

    t0, t1, t2 = ("Average drawdown vs average recovery profit",
                  "Recovery profit of each drawdown", "Average recovery profit by drawdown size")
    t3, t4, t5 = ("How long recoveries take (days, trough to new high)",
                  "Average days to recover by drawdown size", "Drawdown depth vs days to recover")

    if rec.empty:
        for ax, t in zip(axes.flat, (t0, t1, t2, t3, t4, t5)):
            _no_data(ax, t, "No fully-recovered drawdowns")
    else:
        # (0,0) average depth vs average / median recovery profit
        ax = axes[0, 0]
        labels = ["Avg drawdown\ndepth", "Avg profit made\nrecovering", "Median profit made\nrecovering"]
        vals = [summ["avg_depth_usd"], summ["avg_recovery_profit_usd"], summ["median_recovery_profit_usd"]]
        bars = ax.bar(labels, vals, color=[_RED, _GREEN, "#82c99b"], edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"${v:,.0f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(t0)
        ax.set_ylabel("USD")

        # (0,1) recovery profit of each drawdown, in time order
        ax = axes[0, 1]
        ax.bar(np.arange(1, len(rec) + 1), rec["recovery_profit_usd"], color=_GREEN, edgecolor="white")
        ax.axhline(summ["avg_recovery_profit_usd"], color=_DARK, linestyle="--", linewidth=1.2,
                   label=f"Average ${summ['avg_recovery_profit_usd']:,.0f}")
        ax.set_title(t1)
        ax.set_xlabel("Recovered drawdown # (oldest first)")
        ax.set_ylabel("Profit made climbing out ($)")
        ax.legend(fontsize=8)

        buckets = _depth_buckets(rec)

        # (0,2) average recovery profit by depth bucket
        ax = axes[0, 2]
        if buckets is None:
            _no_data(ax, t2, "Too few recovered drawdowns to split by size")
        else:
            lab_series, order = buckets
            means = [float(rec.loc[lab_series == lb, "recovery_profit_usd"].mean()) for lb in order]
            counts = [int((lab_series == lb).sum()) for lb in order]
            bars = ax.bar(order, means, color=_GREEN, edgecolor="white")
            for b, v, n in zip(bars, means, counts):
                ax.text(b.get_x() + b.get_width() / 2, v, f"${v:,.0f}\nn={n}", ha="center", va="bottom", fontsize=8)
            ax.set_title(t2)
            ax.set_xlabel("Drawdown depth bucket (quartiles)")
            ax.set_ylabel("Average recovery profit ($)")
            ax.tick_params(axis="x", labelsize=8)

        # (1,0) distribution of days to recover
        ax = axes[1, 0]
        days = rec["days_to_recover"].to_numpy()
        ax.hist(days, bins=min(25, max(5, len(days) // 2)), color="#8e44ad", edgecolor="white", alpha=0.85)
        ax.axvline(summ["avg_days_to_recover"], color=_DARK, linestyle="--", linewidth=1.2,
                   label=f"Average {summ['avg_days_to_recover']:.1f} d")
        ax.axvline(summ["median_days_to_recover"], color=_BLUE, linestyle=":", linewidth=1.2,
                   label=f"Median {summ['median_days_to_recover']:.1f} d")
        ax.set_title(f"{t3} — longest {summ['longest_days_to_recover']:.0f} d")
        ax.set_xlabel("Days from trough to new equity high")
        ax.set_ylabel("Number of drawdowns")
        ax.legend(fontsize=8)

        # (1,1) average days to recover by depth bucket
        ax = axes[1, 1]
        if buckets is None:
            _no_data(ax, t4, "Too few recovered drawdowns to split by size")
        else:
            lab_series, order = buckets
            means = [float(rec.loc[lab_series == lb, "days_to_recover"].mean()) for lb in order]
            counts = [int((lab_series == lb).sum()) for lb in order]
            bars = ax.bar(order, means, color="#8e44ad", edgecolor="white")
            for b, v, n in zip(bars, means, counts):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} d\nn={n}", ha="center", va="bottom", fontsize=8)
            ax.set_title(t4)
            ax.set_xlabel("Drawdown depth bucket (quartiles)")
            ax.set_ylabel("Average days to recover")
            ax.tick_params(axis="x", labelsize=8)

        # (1,2) depth vs days scatter
        ax = axes[1, 2]
        ax.scatter(rec["depth_usd"], rec["days_to_recover"], color="#8e44ad", alpha=0.6, edgecolor="white")
        ax.axhline(summ["avg_days_to_recover"], color=_DARK, linestyle="--", linewidth=1.0,
                   label=f"Average {summ['avg_days_to_recover']:.1f} d")
        ax.set_title(t5)
        ax.set_xlabel("Drawdown depth ($)")
        ax.set_ylabel("Days to recover")
        ax.legend(fontsize=8)

    if summ["still_open"]:
        open_row = table[~table["recovered"]].iloc[-1]
        fig.text(0.5, 0.005,
                 f"Still open at the end of the data: ${open_row['depth_usd']:,.0f} deep, "
                 f"{open_row['days_open_so_far']:.0f} days since the trough (not counted in the averages).",
                 ha="center", fontsize=9, style="italic")

    for ax in axes.flat:  # headroom so value labels above the bars don't touch the titles
        ax.margins(y=0.12)
    plt.tight_layout(rect=(0, 0.02, 1, 1))
    path = out_dir / f"{prefix}drawdown_recovery_stats.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    csv_path = out_dir / f"{prefix}drawdown_recovery_stats.csv"
    table.to_csv(csv_path, index=False)

    print("\n--- Drawdown recovery (profit & time) ---")
    print(f"  {head}")
    print(f"  Chart saved: {path}")
    return path


# --------------------------------------------------------------------------- entry point


def plot_monthly_and_recovery(trades_df: pd.DataFrame, symbol: str, out_dir: Path | str, title_suffix: str = "") -> dict | None:
    """Save the monthly-profit chart and the drawdown-recovery profit/time chart.

    Safe to call unconditionally alongside the other chart functions.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _prep(trades_df)
    if df.empty:
        return None

    slug = _slug(title_suffix)
    prefix = f"{symbol}_" + (f"{slug}_" if slug else "")
    title_bit = f" — {title_suffix}" if title_suffix else ""

    return {
        "monthly_chart": plot_monthly_profit(df, symbol, out_dir, prefix, title_bit),
        "recovery_chart": plot_recovery_stats(df, symbol, out_dir, prefix, title_bit),
    }
