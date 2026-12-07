"""Intra-trade profit swing: how far each trade's OPEN profit moved between the
entry and the exit -- a "mini drawdown and equity" detector inside every trade.

The C++ engine records, per trade (core/simulation/simulator.h):
  mae_usd        worst open P&L reached (<= 0)   -- max adverse excursion
  mfe_usd        best open P&L reached (>= 0)    -- max favourable excursion
  risk_usd       the stop distance in dollars    -- 1R
  open_pnl_path  open P&L in dollars at 21 evenly spaced moments from entry to exit, '|'-joined
All of it is marked to raw bid (long) / ask (short) ticks, gross of commission.

Two dashboards are drawn from it, same four panels each:
  {SYMBOL}_trade_swing.png      in R-multiples (open P&L / risk_usd; -1R is the stop-loss level),
                                so trades on different symbols and lot sizes compare directly
  {SYMBOL}_trade_swing_usd.png  in dollars (the actual money swung; the dotted line is the AVERAGE
                                stop-loss in dollars, since each trade's own stop differs)
plus {SYMBOL}_trade_swing_summary.csv with the numbers in both units.
Older trades.csv files without the new columns are skipped with a message --
re-run the backtest to record them.
"""

from __future__ import annotations

from pathlib import Path

from core.reporting import mpl_setup  # noqa: F401  (sets Agg + number formatting before pyplot)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("mae_usd", "mfe_usd", "risk_usd", "open_pnl_path", "pnl")
WIN_COLOR = "#2ecc71"
LOSS_COLOR = "#e74c3c"
ALL_COLOR = "#34495e"


def has_swing_data(trades_df: pd.DataFrame) -> bool:
    return all(c in trades_df.columns for c in REQUIRED_COLUMNS)


def swing_table(trades_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Per-trade swing in R and dollars, plus the (n_trades x n_points) path matrices (R, dollars).

    Trades with no usable risk or path (risk_usd <= 0, empty/unparseable path) are dropped.
    Columns: mae_r/mfe_r/final_r (R), mae_usd/mfe_usd/final_usd (dollars; final = net pnl),
    risk_usd, exit_reason, is_win.
    """
    cols = ["mae_r", "mfe_r", "final_r", "mae_usd", "mfe_usd", "final_usd", "risk_usd", "exit_reason", "is_win"]
    df = trades_df.copy()
    df["risk_usd"] = pd.to_numeric(df["risk_usd"], errors="coerce")
    df = df[df["risk_usd"] > 0]
    df = df[df["open_pnl_path"].astype(str).str.contains(r"\|", regex=True, na=False)]

    paths: list[list[float]] = []
    keep: list[bool] = []
    width = None
    for s in df["open_pnl_path"].astype(str):
        try:
            vals = [float(x) for x in s.split("|")]
        except ValueError:
            keep.append(False)
            continue
        if width is None:
            width = len(vals)
        if len(vals) != width:
            keep.append(False)
            continue
        paths.append(vals)
        keep.append(True)
    df = df[keep]
    if df.empty:
        return pd.DataFrame(columns=cols), np.empty((0, 0)), np.empty((0, 0))

    risk = df["risk_usd"].to_numpy(dtype=float)
    mae = df["mae_usd"].to_numpy(dtype=float)
    mfe = df["mfe_usd"].to_numpy(dtype=float)
    pnl = df["pnl"].to_numpy(dtype=float)
    out = pd.DataFrame(
        {
            "mae_r": mae / risk,
            "mfe_r": mfe / risk,
            "final_r": pnl / risk,
            "mae_usd": mae,
            "mfe_usd": mfe,
            "final_usd": pnl,
            "risk_usd": risk,
            "exit_reason": df["exit_reason"].to_numpy() if "exit_reason" in df.columns else "n/a",
            "is_win": pnl > 0,
        },
        index=df.index,
    )
    path_usd = np.array(paths, dtype=float)
    return out, path_usd / risk[:, None], path_usd


def swing_summary(swing: pd.DataFrame) -> pd.DataFrame:
    """One row per group (all / winners / losers / each exit reason) of average swing stats, in R and dollars."""
    groups: list[tuple[str, pd.DataFrame]] = [("All trades", swing)]
    if swing["is_win"].any():
        groups.append(("Winners", swing[swing["is_win"]]))
    if (~swing["is_win"]).any():
        groups.append(("Losers", swing[~swing["is_win"]]))
    for reason, g in swing.groupby("exit_reason"):
        groups.append((f"Exit: {reason}", g))

    rows = []
    for name, g in groups:
        rows.append(
            {
                "group": name,
                "trades": len(g),
                "avg_mae_r": g["mae_r"].mean(),
                "avg_mfe_r": g["mfe_r"].mean(),
                "avg_final_r": g["final_r"].mean(),
                "avg_swing_range_r": (g["mfe_r"] - g["mae_r"]).mean(),
                "avg_giveback_r": (g["mfe_r"] - g["final_r"]).mean(),
                "avg_mae_usd": g["mae_usd"].mean(),
                "avg_mfe_usd": g["mfe_usd"].mean(),
                "avg_final_usd": g["final_usd"].mean(),
                "avg_swing_range_usd": (g["mfe_usd"] - g["mae_usd"]).mean(),
                "avg_giveback_usd": (g["mfe_usd"] - g["final_usd"]).mean(),
                "avg_risk_usd": g["risk_usd"].mean(),
                "pct_touched_minus_1r": 100.0 * (g["mae_r"] <= -1.0).mean(),
            }
        )
    return pd.DataFrame(rows)


def _slug(suffix: str) -> str:
    return suffix.replace(" ", "_").replace("-", "_").lower() if suffix else ""


def _money(x: float) -> str:
    return f"{'-' if x < 0 else '+'}${abs(x):,.0f}"


def _draw_dashboard(swing: pd.DataFrame, path: np.ndarray, unit: str, symbol: str, title_bit: str,
                    summary: pd.DataFrame, png: Path) -> None:
    """One 4-panel dashboard. unit is "R" (values / risk_usd) or "$" (actual dollars)."""
    is_r = unit == "R"
    suf = "r" if is_r else "usd"
    mae, mfe, final = swing[f"mae_{suf}"], swing[f"mfe_{suf}"], swing[f"final_{suf}"]
    median_risk = float(swing["risk_usd"].median())
    stop_level = -1.0 if is_r else -median_risk
    stop_label = " stop-loss (-1R)" if is_r else f" average stop-loss (-${median_risk:,.0f})"
    fmt = (lambda v: f"{v:+.2f}R") if is_r else _money
    ylab = "Open profit (R)" if is_r else "Open profit ($)"

    n_points = path.shape[1]
    x = np.linspace(0, 100, n_points)
    wins = swing["is_win"].to_numpy()

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    sub = "1R = stop-loss distance" if is_r else "dollars; dotted line = average stop-loss"
    fig.suptitle(f"{symbol} profit swing inside trades{title_bit}  ({len(swing)} trades, {sub})",
                 fontsize=14, fontweight="bold")

    # 1) Average open-P&L path from entry to exit.
    ax = axes[0, 0]
    lo, hi = np.percentile(path, [25, 75], axis=0)
    ax.fill_between(x, lo, hi, color=ALL_COLOR, alpha=0.12, label="All trades: middle 50%")
    ax.plot(x, path.mean(axis=0), color=ALL_COLOR, linewidth=2.5, label=f"All trades (avg of {len(swing)})")
    if wins.any():
        ax.plot(x, path[wins].mean(axis=0), color=WIN_COLOR, linewidth=2, label=f"Winners ({int(wins.sum())})")
    if (~wins).any():
        ax.plot(x, path[~wins].mean(axis=0), color=LOSS_COLOR, linewidth=2, label=f"Losers ({int((~wins).sum())})")
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.axhline(stop_level, color=LOSS_COLOR, linestyle=":", linewidth=1.5)
    ax.text(100, stop_level, stop_label, color=LOSS_COLOR, va="bottom", ha="right", fontsize=9)
    ax.set_title("Average open profit from entry to exit")
    ax.set_xlabel("% of the trade's life (0 = entry, 100 = exit)")
    ax.set_ylabel(ylab)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)

    # 2) Worst dip vs best peak, every trade.
    ax = axes[0, 1]
    ax.scatter(mae[~swing["is_win"]], mfe[~swing["is_win"]], s=28, color=LOSS_COLOR, alpha=0.6, label="Loss")
    ax.scatter(mae[swing["is_win"]], mfe[swing["is_win"]], s=28, color=WIN_COLOR, alpha=0.6, label="Win")
    ax.axvline(stop_level, color=LOSS_COLOR, linestyle=":", linewidth=1.5)
    ax.axvline(0, color="grey", linestyle="--", linewidth=1)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_title("Worst dip vs best peak (each dot = one trade)")
    ax.set_xlabel(("Worst open profit reached (R)" if is_r else "Worst open profit reached ($)")
                  + "  — left of the dotted line went past the stop level")
    ax.set_ylabel("Best open profit reached (R)" if is_r else "Best open profit reached ($)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)

    # 3) Average worst / best / final by how the trade ended.
    ax = axes[1, 0]
    by_reason = swing.groupby("exit_reason").agg(
        n=(f"final_{suf}", "size"), mae=(f"mae_{suf}", "mean"), mfe=(f"mfe_{suf}", "mean"),
        final=(f"final_{suf}", "mean")).sort_values("n", ascending=False).head(6)
    pos = np.arange(len(by_reason))
    w = 0.26
    ax.bar(pos - w, by_reason["mae"], w, color=LOSS_COLOR, label="Avg worst dip")
    ax.bar(pos, by_reason["mfe"], w, color=WIN_COLOR, label="Avg best peak")
    ax.bar(pos + w, by_reason["final"], w, color=ALL_COLOR, label="Avg final result (net)")
    ax.axhline(0, color="grey", linewidth=1)
    ax.axhline(stop_level, color=LOSS_COLOR, linestyle=":", linewidth=1.2)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{r}\n(n={int(n)})" for r, n in zip(by_reason.index, by_reason["n"])], fontsize=9)
    ax.set_title("Swing by how the trade ended")
    ax.set_ylabel("R" if is_r else "Dollars ($)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="best", fontsize=9)

    # 4) Profit given back: best peak minus where the trade finally closed.
    ax = axes[1, 1]
    giveback = (mfe - final).to_numpy()
    ax.hist(giveback, bins=30, color=ALL_COLOR, alpha=0.8)
    ax.axvline(giveback.mean(), color="orange", linewidth=2, label=f"Average: {giveback.mean():.2f}R" if is_r
               else f"Average: ${giveback.mean():,.0f}")
    ax.set_title("Profit given back (best peak − final result)")
    ax.set_xlabel("R given back before the trade closed" if is_r else "Dollars given back before the trade closed ($)")
    ax.set_ylabel("Trades")
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    row = summary.iloc[0]
    ax.text(0.98, 0.95,
            f"Avg worst dip {fmt(row[f'avg_mae_{suf}'])}\nAvg best peak {fmt(row[f'avg_mfe_{suf}'])}\n"
            f"Avg final (net) {fmt(row[f'avg_final_{suf}'])}\n"
            f"Avg swing range {fmt(row[f'avg_swing_range_{suf}']).lstrip('+')}\n"
            f"{row['pct_touched_minus_1r']:.0f}% of trades dipped to the stop level or worse",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85})

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print(f"Trade swing chart ({unit}) saved to {png}")


def plot_trade_swing(
    trades_df: pd.DataFrame,
    symbol: str,
    out_dir: Path | str,
    title_suffix: str = "",
) -> Path | None:
    """Save the intra-trade swing dashboards (R and dollars) + summary CSV. Returns the R-dashboard PNG
    path, or None if there is nothing to draw (no trades, or a trades file recorded before this feature)."""
    if trades_df.empty:
        return None
    if not has_swing_data(trades_df):
        print("Trade swing chart skipped: trades file has no mae_usd/mfe_usd/risk_usd/open_pnl_path columns "
              "(recorded before this feature) -- re-run the backtest to create them.")
        return None

    swing, path_r, path_usd = swing_table(trades_df)
    if swing.empty:
        print("Trade swing chart skipped: no trade has a usable risk and path.")
        return None

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = _slug(title_suffix)
    prefix = f"{symbol}_" + (f"{slug}_" if slug else "")
    summary = swing_summary(swing)
    summary.to_csv(out_dir / f"{prefix}trade_swing_summary.csv", index=False)

    title_bit = f" — {title_suffix}" if title_suffix else ""
    png_r = out_dir / f"{prefix}trade_swing.png"
    _draw_dashboard(swing, path_r, "R", symbol, title_bit, summary, png_r)
    _draw_dashboard(swing, path_usd, "$", symbol, title_bit, summary, out_dir / f"{prefix}trade_swing_usd.png")
    return png_r
