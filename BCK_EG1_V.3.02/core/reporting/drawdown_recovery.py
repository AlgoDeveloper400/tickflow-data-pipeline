"""Block-window drawdown/profit and drawdown-recovery charts.

Three questions this module answers:
  - Chop the trade sequence into consecutive, non-overlapping blocks of
    10 / 20 / 30 trades. Per block size: what's the worst peak-to-trough
    drawdown seen in any one block, and what's the average? Same for profit.
  - Rank actual drawdown episodes (equity peak -> trough -> new equity high)
    by depth and, for the worst ones, how much profit was made climbing
    back out.
  - In multi-symbol (portfolio) runs, which symbol drives the block-window
    drawdown/profit numbers and which symbols did the damage / did the
    recovering during the portfolio's worst episodes.
"""

from __future__ import annotations

from pathlib import Path

from core.reporting import mpl_setup  # noqa: F401  (sets Agg + fast PNG before pyplot)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_WINDOW_SIZES = (10, 20, 30)
_WINDOW_COLORS = {10: "#2980b9", 20: "#8e44ad", 30: "#c0392b"}
_MAX_LABELED_BLOCKS = 25


def _slug(suffix: str) -> str:
    return suffix.replace(" ", "_").replace("-", "_").lower() if suffix else ""


def _prep(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df.empty:
        return trades_df.copy()
    df = trades_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["pnl"] = pd.to_numeric(df["pnl"], errors="coerce").fillna(0.0)
    df["equity"] = df["pnl"].cumsum()
    return df


def _local_max_drawdown(values: np.ndarray) -> float:
    """Worst peak-to-trough dip within `values`, treating the block's own start as the peak baseline."""
    equity = np.concatenate(([0.0], np.cumsum(values)))
    running_max = np.maximum.accumulate(equity)
    return float((running_max - equity).max())


def _block_stats(pnl: pd.Series, n: int) -> dict:
    values = pnl.to_numpy()
    n_blocks = len(values) // n
    if n_blocks == 0:
        return {
            "window_size": n, "n_blocks": 0, "trades_excluded": len(values),
            "avg_drawdown_usd": float("nan"), "worst_drawdown_usd": float("nan"),
            "avg_profit_usd": float("nan"), "worst_profit_usd": float("nan"), "best_profit_usd": float("nan"),
            "block_drawdowns": [], "block_profits": [],
        }
    block_dd = []
    block_profit = []
    for b in range(n_blocks):
        chunk = values[b * n:(b + 1) * n]
        block_dd.append(_local_max_drawdown(chunk))
        block_profit.append(float(chunk.sum()))
    return {
        "window_size": n,
        "n_blocks": n_blocks,
        "trades_excluded": len(values) - n_blocks * n,
        "avg_drawdown_usd": float(np.mean(block_dd)),
        "worst_drawdown_usd": float(np.max(block_dd)),
        "avg_profit_usd": float(np.mean(block_profit)),
        "worst_profit_usd": float(np.min(block_profit)),
        "best_profit_usd": float(np.max(block_profit)),
        "block_drawdowns": block_dd,
        "block_profits": block_profit,
    }


def _thin_ticks(ax, n_blocks: int) -> None:
    if n_blocks <= _MAX_LABELED_BLOCKS:
        ax.set_xticks(np.arange(1, n_blocks + 1))
        ax.tick_params(axis="x", labelsize=7, rotation=90)
        return
    step = int(np.ceil(n_blocks / _MAX_LABELED_BLOCKS))
    ticks = np.arange(1, n_blocks + 1, step)
    ax.set_xticks(ticks)
    ax.tick_params(axis="x", labelsize=7, rotation=90)


def plot_block_window_analysis(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str):
    if len(df) < min(_WINDOW_SIZES):
        return None, None

    stats = {n: _block_stats(df["pnl"], n) for n in _WINDOW_SIZES}

    fig, axes = plt.subplots(3, 2, figsize=(14, 13))
    fig.suptitle(
        f"{symbol} — worst drawdown & profit, every 10 / 20 / 30 trades{title_bit}",
        fontsize=14, fontweight="bold",
    )

    for row, n in enumerate(_WINDOW_SIZES):
        s = stats[n]
        n_blocks = s["n_blocks"]

        ax = axes[row, 0]
        if n_blocks == 0:
            ax.text(0.5, 0.5, f"Fewer than {n} trades", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"Worst drawdown per {n}-trade block")
        else:
            block_idx = np.arange(1, n_blocks + 1)
            dd = np.array(s["block_drawdowns"])
            worst_i = int(np.argmax(dd))
            colors = ["#c0392b" if i == worst_i else "#e08a7c" for i in range(n_blocks)]
            ax.bar(block_idx, dd, color=colors, edgecolor="white")
            ax.axhline(s["avg_drawdown_usd"], color="#2c3e50", linestyle="--", linewidth=1.2,
                       label=f"Average ${s['avg_drawdown_usd']:,.0f}")
            ax.set_title(f"Worst drawdown per {n}-trade block (worst: ${s['worst_drawdown_usd']:,.0f})")
            ax.set_xlabel(f"Block # ({n} trades each)")
            ax.set_ylabel("Drawdown ($)")
            ax.legend(fontsize=8)
            _thin_ticks(ax, n_blocks)

        ax = axes[row, 1]
        if n_blocks == 0:
            ax.text(0.5, 0.5, f"Fewer than {n} trades", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"Profit per {n}-trade block")
        else:
            block_idx = np.arange(1, n_blocks + 1)
            profit = np.array(s["block_profits"])
            colors = ["#27ae60" if v >= 0 else "#c0392b" for v in profit]
            ax.bar(block_idx, profit, color=colors, edgecolor="white")
            ax.axhline(s["avg_profit_usd"], color="#2c3e50", linestyle="--", linewidth=1.2,
                       label=f"Average ${s['avg_profit_usd']:,.0f}")
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_title(f"Profit per {n}-trade block")
            ax.set_xlabel(f"Block # ({n} trades each)")
            ax.set_ylabel("Profit ($)")
            ax.legend(fontsize=8)
            _thin_ticks(ax, n_blocks)

    plt.tight_layout()
    path = out_dir / f"{prefix}block_window_drawdown_profit.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary_rows = [
        {k: v for k, v in stats[n].items() if k not in ("block_drawdowns", "block_profits")}
        for n in _WINDOW_SIZES
    ]
    summary_df = pd.DataFrame(summary_rows)
    csv_path = out_dir / f"{prefix}block_window_summary.csv"
    summary_df.to_csv(csv_path, index=False)

    print("\n--- Block-window drawdown/profit (every 10/20/30 trades) ---")
    for row in summary_rows:
        if row["n_blocks"] == 0:
            print(f"  {row['window_size']:>2}-trade blocks: not enough trades")
            continue
        print(
            f"  {row['window_size']:>2}-trade blocks (n={row['n_blocks']}): "
            f"worst DD ${row['worst_drawdown_usd']:,.0f} | avg DD ${row['avg_drawdown_usd']:,.0f} | "
            f"avg profit ${row['avg_profit_usd']:,.0f}"
        )
    print(f"  Chart saved: {path}")
    return path, csv_path


def _drawdown_episodes(equity: np.ndarray, dates: pd.Series) -> list[dict]:
    """Peak -> trough -> new-equity-high cycles, classic max-drawdown-duration scan."""
    n = len(equity)
    if n == 0:
        return []
    episodes: list[dict] = []
    peak_idx = 0
    peak_val = equity[0]
    trough_idx = 0
    trough_val = equity[0]
    for j in range(1, n):
        if equity[j] > peak_val:
            if trough_val < peak_val:
                episodes.append({
                    "peak_idx": peak_idx, "trough_idx": trough_idx, "recovery_idx": j,
                    "peak_val": peak_val, "trough_val": trough_val, "recovery_val": equity[j],
                })
            peak_idx = j
            peak_val = equity[j]
            trough_idx = j
            trough_val = equity[j]
        elif equity[j] < trough_val:
            trough_idx = j
            trough_val = equity[j]
    if trough_val < peak_val:
        episodes.append({
            "peak_idx": peak_idx, "trough_idx": trough_idx, "recovery_idx": None,
            "peak_val": peak_val, "trough_val": trough_val, "recovery_val": equity[-1],
        })

    for ep in episodes:
        ep["depth_usd"] = ep["peak_val"] - ep["trough_val"]
        ep["depth_pct"] = (ep["depth_usd"] / ep["peak_val"] * 100.0) if ep["peak_val"] > 0 else float("nan")
        ep["trades_to_trough"] = ep["trough_idx"] - ep["peak_idx"]
        ep["recovered"] = ep["recovery_idx"] is not None
        ep["trades_to_recover"] = (ep["recovery_idx"] - ep["trough_idx"]) if ep["recovered"] else None
        ep["profit_after_trough"] = ep["recovery_val"] - ep["trough_val"]
        ep["peak_date"] = dates.iloc[ep["peak_idx"]]
        ep["trough_date"] = dates.iloc[ep["trough_idx"]]
    return episodes


def plot_massive_drawdown_recovery(
    df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str, top_n: int = 5
):
    equity = df["equity"].to_numpy()
    episodes = _drawdown_episodes(equity, df["date"])
    if not episodes:
        return None, None

    episodes_df = pd.DataFrame([
        {
            "peak_date": ep["peak_date"], "trough_date": ep["trough_date"],
            "peak_idx": ep["peak_idx"], "trough_idx": ep["trough_idx"], "recovery_idx": ep["recovery_idx"],
            "depth_usd": ep["depth_usd"], "depth_pct": ep["depth_pct"],
            "trades_to_trough": ep["trades_to_trough"], "trades_to_recover": ep["trades_to_recover"],
            "profit_after_trough": ep["profit_after_trough"], "recovered": ep["recovered"],
        }
        for ep in episodes
    ])
    csv_path = out_dir / f"{prefix}drawdown_episodes.csv"
    episodes_df.to_csv(csv_path, index=False)

    worst = sorted(episodes, key=lambda e: -e["depth_usd"])[:top_n]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"{symbol} — biggest drawdowns & the profit made climbing back out{title_bit}",
        fontsize=14, fontweight="bold",
    )

    ax = axes[0, 0]
    trade_idx = np.arange(1, len(df) + 1)
    ax.plot(trade_idx, equity, color="#2c3e50", linewidth=1.2)
    for ep in worst:
        ax.axvspan(ep["peak_idx"] + 1, ep["trough_idx"] + 1, color="#c0392b", alpha=0.2)
        end = (ep["recovery_idx"] + 1) if ep["recovery_idx"] is not None else len(df)
        ax.axvspan(ep["trough_idx"] + 1, end, color="#27ae60", alpha=0.12)
    ax.set_title(f"Equity curve — top {len(worst)} drawdowns (red) & recoveries (green)")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Cumulative PnL ($)")

    ax = axes[0, 1]
    labels = [f"{ep['peak_date']:%Y-%m-%d} ({ep['trades_to_trough']}t)" for ep in worst][::-1]
    depths = [ep["depth_usd"] for ep in worst][::-1]
    bars = ax.barh(labels, depths, color="#c0392b", edgecolor="white")
    ax.set_title("Depth of biggest drawdowns")
    ax.set_xlabel("USD lost, peak to trough")
    for bar, val in zip(bars, depths):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" ${val:,.0f}", va="center", fontsize=8)

    ax = axes[1, 0]
    profits = [ep["profit_after_trough"] for ep in worst][::-1]
    recovered_flags = [ep["recovered"] for ep in worst][::-1]
    colors = ["#27ae60" if r else "#95a5a6" for r in recovered_flags]
    bars = ax.barh(labels, profits, color=colors, edgecolor="white")
    ax.set_title("Profit made climbing back out (green = fully recovered, grey = still climbing)")
    ax.set_xlabel("USD gained, trough to recovery")
    for bar, val in zip(bars, profits):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" ${val:,.0f}", va="center", fontsize=8)

    ax = axes[1, 1]
    recovered_eps = [e for e in episodes if e["recovered"]]
    if recovered_eps:
        xs = [e["depth_usd"] for e in recovered_eps]
        ys = [e["trades_to_recover"] for e in recovered_eps]
        ax.scatter(xs, ys, color="#8e44ad", alpha=0.6, edgecolor="white")
        for n in _WINDOW_SIZES:
            ax.axhline(n, color=_WINDOW_COLORS[n], linestyle="--", linewidth=1, alpha=0.6, label=f"{n} trades")
        ax.set_title("Drawdown depth vs trades needed to recover")
        ax.set_xlabel("Depth ($)")
        ax.set_ylabel("Trades to recover")
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, "No fully-recovered drawdowns yet", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Drawdown depth vs trades needed to recover")

    plt.tight_layout()
    path = out_dir / f"{prefix}massive_drawdown_recovery.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n--- Massive drawdown recovery (top {} by depth) ---".format(len(worst)))
    for ep in worst:
        status = "recovered" if ep["recovered"] else "still climbing"
        print(
            f"  DD ${ep['depth_usd']:,.0f} starting {ep['peak_date']:%Y-%m-%d} -> "
            f"profit after ${ep['profit_after_trough']:,.0f} ({status})"
        )
    print(f"  Chart saved: {path}")
    return path, csv_path


def plot_symbol_drawdown_contribution(
    df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str, top_n: int = 5
):
    """Per-symbol block-window stats plus each symbol's PnL share during the portfolio's worst episodes.

    No-op for single-symbol runs.
    """
    if "symbol" not in df.columns or df["symbol"].nunique() < 2:
        return None

    symbols = sorted(df["symbol"].dropna().unique().tolist())
    sym_stats = {
        sym: {n: _block_stats(df.loc[df["symbol"] == sym, "pnl"].reset_index(drop=True), n) for n in _WINDOW_SIZES}
        for sym in symbols
    }

    episodes = _drawdown_episodes(df["equity"].to_numpy(), df["date"])
    worst = sorted(episodes, key=lambda e: -e["depth_usd"])[:top_n]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"{symbol} — per-symbol drawdown/profit contribution{title_bit}", fontsize=14, fontweight="bold")
    x = np.arange(len(symbols))
    width = 0.25
    cmap = plt.cm.tab10(np.linspace(0, 1, max(len(symbols), 1)))

    ax = axes[0, 0]
    for i, n in enumerate(_WINDOW_SIZES):
        vals = [sym_stats[s][n]["avg_drawdown_usd"] for s in symbols]
        ax.bar(x + (i - 1) * width, vals, width, color=_WINDOW_COLORS[n], label=f"{n}-trade blocks", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(symbols, rotation=30, ha="right")
    ax.set_title("Average block-window drawdown by symbol")
    ax.set_ylabel("USD")
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    for i, n in enumerate(_WINDOW_SIZES):
        vals = [sym_stats[s][n]["avg_profit_usd"] for s in symbols]
        ax.bar(x + (i - 1) * width, vals, width, color=_WINDOW_COLORS[n], label=f"{n}-trade blocks", edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(symbols, rotation=30, ha="right")
    ax.set_title("Average block-window profit by symbol")
    ax.set_ylabel("USD")
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    if worst:
        labels = [f"{ep['peak_date']:%Y-%m-%d}" for ep in worst]
        bottom = np.zeros(len(worst))
        for sidx, sym in enumerate(symbols):
            sym_df = df[df["symbol"] == sym]
            vals = [
                float(sym_df[(sym_df.index >= ep["peak_idx"]) & (sym_df.index <= ep["trough_idx"])]["pnl"].sum())
                for ep in worst
            ]
            ax.bar(labels, vals, bottom=bottom, color=cmap[sidx], label=str(sym), edgecolor="white")
            bottom += np.array(vals)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("Each symbol's PnL during the worst drawdowns (decline phase)")
        ax.set_ylabel("USD")
        ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.tick_params(axis="x", rotation=30)
    else:
        ax.text(0.5, 0.5, "No drawdown episodes", ha="center", va="center", transform=ax.transAxes)

    ax = axes[1, 1]
    if worst:
        labels = [f"{ep['peak_date']:%Y-%m-%d}" for ep in worst]
        bottom = np.zeros(len(worst))
        for sidx, sym in enumerate(symbols):
            sym_df = df[df["symbol"] == sym]
            vals = []
            for ep in worst:
                end_idx = ep["recovery_idx"] if ep["recovery_idx"] is not None else len(df) - 1
                span = sym_df[(sym_df.index > ep["trough_idx"]) & (sym_df.index <= end_idx)]
                vals.append(float(span["pnl"].sum()))
            ax.bar(labels, vals, bottom=bottom, color=cmap[sidx], label=str(sym), edgecolor="white")
            bottom += np.array(vals)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title("Each symbol's PnL during the recovery phase")
        ax.set_ylabel("USD")
        ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.tick_params(axis="x", rotation=30)
    else:
        ax.text(0.5, 0.5, "No drawdown episodes", ha="center", va="center", transform=ax.transAxes)

    plt.tight_layout()
    path = out_dir / f"{prefix}symbol_drawdown_contribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Symbol drawdown contribution saved to {path}")
    return path


def plot_drawdown_recovery(
    trades_df: pd.DataFrame,
    symbol: str,
    out_dir: Path | str,
    title_suffix: str = "",
) -> dict | None:
    """Save block-window drawdown/profit charts, the massive-drawdown-recovery chart,
    and (for multi-symbol runs) the per-symbol contribution chart.

    Safe to call unconditionally alongside plot_trade_analysis() / plot_symbol_breakdown().
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _prep(trades_df)
    if df.empty:
        return None

    slug = _slug(title_suffix)
    prefix = f"{symbol}_" + (f"{slug}_" if slug else "")
    title_bit = f" — {title_suffix}" if title_suffix else ""

    block_path, block_csv = plot_block_window_analysis(df, symbol, out_dir, prefix, title_bit)
    dd_path, dd_csv = plot_massive_drawdown_recovery(df, symbol, out_dir, prefix, title_bit)
    symbol_path = plot_symbol_drawdown_contribution(df, symbol, out_dir, prefix, title_bit)

    return {
        "block_window_chart": block_path,
        "block_window_csv": block_csv,
        "massive_drawdown_chart": dd_path,
        "massive_drawdown_csv": dd_csv,
        "symbol_contribution_chart": symbol_path,
    }
