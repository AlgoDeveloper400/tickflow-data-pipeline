"""Which market regimes is the system profitable in, and which ones do its drawdowns live in?

Every trade is tagged with the regime of ITS OWN symbol on the day it entered, using only days
before that (no look-ahead), from the daily candles (core/analysis/daily_bars.py reads them; they are optional and not included in the
sample data):
  - Volatility: 20-day realized volatility of daily returns, split into Low / Medium / High at
    the symbol's own 33rd / 67th percentile over its whole history.
  - Trend: 60-day return divided by its noise (a t-stat style score). Above +1 = Uptrend,
    below -1 = Downtrend, in between = Sideways.

Two charts:
  - regime_profitability.png : average P&L, win rate and total P&L in each volatility and trend
    regime, a volatility x trend heatmap, a trend x trade-direction heatmap and a plain-text verdict.
  - regime_drawdown_map.png  : what regimes the big drawdowns happened in (decline phases) and what
    regimes the recoveries happened in -- the "is this normal for this system?" answer.

Trades on symbols with no daily candles are left out and the charts say so. Missing days are never
filled in (see classify_days for how holes in the data are handled).
"""

from __future__ import annotations

from pathlib import Path

from core.reporting import mpl_setup  # noqa: F401  (sets Agg + fast PNG before pyplot)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.analysis.daily_bars import load_daily_bars
from core.reporting.drawdown_recovery import _drawdown_episodes, _prep, _slug

VOL_ORDER = ["Low vol", "Medium vol", "High vol"]
TREND_ORDER = ["Downtrend", "Sideways", "Uptrend"]
_VOL_WINDOW, _TREND_WINDOW, _TREND_THRESHOLD = 20, 60, 1.0
_MAX_RETURN_GAP_DAYS = 5  # weekends are 3 days, long holiday weekends 4; more than 5 = data is missing
_MIN_N = 5  # below this a regime's average is noise, not signal
_GREEN, _RED, _GREY, _BLUE, _DARK = "#27ae60", "#c0392b", "#95a5a6", "#2980b9", "#2c3e50"


def _usd(v: float) -> str:
    """Dollar text safe for matplotlib (a pair of bare $ signs would switch on math mode)."""
    return f"\\${v:,.0f}" if v >= 0 else f"-\\${abs(v):,.0f}"


# --------------------------------------------------------------------------- classification


def classify_days(bars: pd.DataFrame) -> pd.DataFrame:
    """Regime label for each bar's day, from the closes up to the PREVIOUS bar only.

    The candle data has holes (missing days / weeks). A return measured across a hole longer than
    _MAX_RETURN_GAP_DAYS is not a daily move, so it is dropped; any window containing one stays
    unlabelled until it has cleared the hole, and the first bar after a hole is unlabelled too (the
    last known regime would be stale)."""
    close = bars.set_index("date")["close"].astype(float)
    gap_days = close.index.to_series().diff().dt.days
    ret = np.log(close).diff()
    ret[gap_days > _MAX_RETURN_GAP_DAYS] = np.nan
    vol = ret.rolling(_VOL_WINDOW).std()
    noise = ret.rolling(_TREND_WINDOW).std() * np.sqrt(_TREND_WINDOW)
    score = ret.rolling(_TREND_WINDOW).sum() / noise.replace(0.0, np.nan)

    lo, hi = vol.quantile(1 / 3), vol.quantile(2 / 3)
    vol_regime = pd.Series(np.where(vol <= lo, VOL_ORDER[0], np.where(vol >= hi, VOL_ORDER[2], VOL_ORDER[1])), index=vol.index)
    vol_regime[vol.isna()] = None
    trend_regime = pd.Series(
        np.where(score >= _TREND_THRESHOLD, TREND_ORDER[2], np.where(score <= -_TREND_THRESHOLD, TREND_ORDER[0], TREND_ORDER[1])),
        index=score.index,
    )
    trend_regime[score.isna()] = None

    out = pd.DataFrame({"vol_regime": vol_regime, "trend_regime": trend_regime}).shift(1)  # known BEFORE the day
    out.loc[gap_days > _MAX_RETURN_GAP_DAYS, ["vol_regime", "trend_regime"]] = None
    return out.reset_index()


def tag_trades(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add vol_regime / trend_regime columns to the (date-sorted) trades. Returns (df, symbols with no bars)."""
    df = df.copy()
    df["vol_regime"] = None
    df["trend_regime"] = None
    entry = pd.to_datetime(df["actual_entry_time"], errors="coerce") if "actual_entry_time" in df.columns else df["date"]
    entry_day = entry.fillna(df["date"]).dt.normalize().astype("datetime64[ns]")
    symbols = df["symbol"].dropna().unique().tolist() if "symbol" in df.columns else []
    missing: list[str] = []
    for sym in symbols:
        bars = load_daily_bars(str(sym))
        if bars is None or len(bars) < _TREND_WINDOW + 5:
            missing.append(str(sym))
            continue
        bars = bars.assign(date=pd.to_datetime(bars["date"]).astype("datetime64[ns]"))  # same unit as the trade dates
        labels = classify_days(bars).dropna(subset=["vol_regime", "trend_regime"]).sort_values("date")
        mask = df["symbol"] == sym
        left = pd.DataFrame({"day": entry_day[mask], "idx": df.index[mask]}).sort_values("day")
        merged = pd.merge_asof(left, labels, left_on="day", right_on="date", direction="backward", tolerance=pd.Timedelta(days=7))
        df.loc[merged["idx"].to_numpy(), "vol_regime"] = merged["vol_regime"].to_numpy()
        df.loc[merged["idx"].to_numpy(), "trend_regime"] = merged["trend_regime"].to_numpy()
    return df, missing


# --------------------------------------------------------------------------- statistics


def regime_stats(df: pd.DataFrame, column: str, order: list[str]) -> pd.DataFrame:
    rows = []
    for name in order:
        sub = df[df[column] == name]
        wins, losses = sub.loc[sub["pnl"] > 0, "pnl"].sum(), -sub.loc[sub["pnl"] < 0, "pnl"].sum()
        rows.append({
            "regime": name,
            "trades": int(len(sub)),
            "win_rate_pct": float((sub["pnl"] > 0).mean() * 100) if len(sub) else float("nan"),
            "avg_pnl_usd": float(sub["pnl"].mean()) if len(sub) else float("nan"),
            "total_pnl_usd": float(sub["pnl"].sum()),
            "profit_factor": float(wins / losses) if losses > 0 else (float("inf") if wins > 0 else float("nan")),
        })
    out = pd.DataFrame(rows)
    total = out["total_pnl_usd"].sum()
    out["share_of_profit_pct"] = out["total_pnl_usd"] / total * 100 if total else float("nan")
    return out


def _direction_series(df: pd.DataFrame) -> pd.Series | None:
    if "direction" not in df.columns:
        return None
    d = df["direction"].astype(str).str.lower().str.strip()
    return d.map(lambda s: "Long" if s in ("long", "buy", "1", "1.0") else ("Short" if s in ("short", "sell", "-1", "-1.0") else None))


def phase_labels(df: pd.DataFrame) -> pd.Series:
    """'decline' / 'recovery' / 'other' per trade, for the bigger drawdowns only (deepest quarter, at least 5)."""
    episodes = _drawdown_episodes(df["equity"].to_numpy(), df["date"])
    phase = pd.Series("other", index=df.index)
    if not episodes:
        return phase
    depths = sorted((e["depth_usd"] for e in episodes), reverse=True)
    keep = max(min(5, len(depths)), int(np.ceil(len(depths) * 0.25)))
    cutoff = depths[keep - 1]
    for e in episodes:
        if e["depth_usd"] < cutoff:
            continue
        end = e["recovery_idx"] if e["recovery_idx"] is not None else len(df) - 1
        phase.iloc[e["peak_idx"] + 1:e["trough_idx"] + 1] = "decline"
        phase.iloc[e["trough_idx"] + 1:end + 1] = "recovery"
    return phase


# --------------------------------------------------------------------------- plotting


def _no_regime_chart(path: Path, symbol: str, title: str, msg: str) -> Path:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12, wrap=True)
    ax.set_title(f"{symbol} — {title}", fontsize=13, fontweight="bold")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def _bars_with_labels(ax, labels, values, ns, fmt, colors, title, ylabel, zero_line=True) -> None:
    x = np.arange(len(labels))
    vals = np.nan_to_num(np.asarray(values, dtype=float))
    bars = ax.bar(x, vals, color=colors, edgecolor="white")
    for b, v, n in zip(bars, vals, ns):
        txt = f"{fmt(v)}\nn={n}" + ("  (few)" if n < _MIN_N else "")
        ax.text(b.get_x() + b.get_width() / 2, v, txt, ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    if zero_line:
        ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.margins(y=0.25)


def _heatmap(ax, grid: np.ndarray, counts: np.ndarray, rows, cols, title: str, cbar_fig) -> None:
    bound = float(np.nanmax(np.abs(grid))) if np.isfinite(grid).any() else 1.0
    im = ax.imshow(grid, cmap="RdYlGn", vmin=-bound or -1, vmax=bound or 1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if counts[i, j] > 0:
                few = "" if counts[i, j] >= _MIN_N else "\n(few)"
                ax.text(j, i, f"{_usd(grid[i, j])}\nn={counts[i, j]}{few}", ha="center", va="center", fontsize=9)
    cbar_fig.colorbar(im, ax=ax, label="Avg P&L per trade ($)", fraction=0.046)
    ax.set_title(title)


def plot_regime_profitability(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str, missing: list[str]):
    path = out_dir / f"{prefix}regime_profitability.png"
    tagged = df.dropna(subset=["vol_regime", "trend_regime"])
    if tagged.empty:
        return _no_regime_chart(path, symbol, "profitability by market regime",
                                "No daily candles for these symbols, so trades cannot be tagged with a regime.\n"
                                "They are optional and are not included in the sample data.")

    vol = regime_stats(tagged, "vol_regime", VOL_ORDER)
    trend = regime_stats(tagged, "trend_regime", TREND_ORDER)
    direction = _direction_series(tagged)

    fig = plt.figure(figsize=(18, 15))
    gs = fig.add_gridspec(3, 3)
    note = f" | left out (no price data): {', '.join(missing)}" if missing else ""
    fig.suptitle(
        f"{symbol} — which market regimes is the system profitable in?{title_bit}\n"
        f"{len(tagged)} trades tagged{note}", fontsize=14, fontweight="bold",
    )

    for row, (stats, order, name) in enumerate(((vol, VOL_ORDER, "volatility"), (trend, TREND_ORDER, "trend"))):
        labels, ns = stats["regime"].tolist(), stats["trades"].tolist()
        palette = {"Low vol": "#85c1e9", "Medium vol": "#3498db", "High vol": "#1b4f72",
                   "Downtrend": "#e67e22", "Sideways": _GREY, "Uptrend": "#16a085"}
        colors = [palette[l] for l in labels]
        ax = fig.add_subplot(gs[row, 0])
        _bars_with_labels(ax, labels, stats["avg_pnl_usd"], ns, _usd, colors, f"Average P&L per trade by {name} regime", "USD per trade")
        ax = fig.add_subplot(gs[row, 1])
        _bars_with_labels(ax, labels, stats["win_rate_pct"], ns, lambda v: f"{v:.0f}%", colors, f"Win rate by {name} regime", "Win rate (%)", zero_line=False)
        overall_wr = float((tagged["pnl"] > 0).mean() * 100)
        ax.axhline(overall_wr, color=_DARK, linestyle="--", linewidth=1.1, label=f"All trades {overall_wr:.0f}%")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8, loc="lower right")
        ax = fig.add_subplot(gs[row, 2])
        _bars_with_labels(ax, labels, stats["total_pnl_usd"], ns, _usd, colors, f"Total P&L by {name} regime", "USD")

    # heatmaps
    def _grid(rows_col, rows_order, cols_col, cols_order, frame, rows_series=None):
        g = np.full((len(rows_order), len(cols_order)), np.nan)
        c = np.zeros((len(rows_order), len(cols_order)), dtype=int)
        rs = rows_series if rows_series is not None else frame[rows_col]
        for i, r in enumerate(rows_order):
            for j, k in enumerate(cols_order):
                sub = frame.loc[(rs == r) & (frame[cols_col] == k), "pnl"]
                c[i, j] = len(sub)
                if len(sub):
                    g[i, j] = float(sub.mean())
        return g, c

    ax = fig.add_subplot(gs[2, 0])
    g1, c1 = _grid("vol_regime", VOL_ORDER, "trend_regime", TREND_ORDER, tagged)
    _heatmap(ax, g1, c1, VOL_ORDER, TREND_ORDER, "Average P&L per trade: volatility x trend", fig)

    ax = fig.add_subplot(gs[2, 1])
    if direction is not None and direction.notna().any():
        g2, c2 = _grid(None, ["Long", "Short"], "trend_regime", TREND_ORDER, tagged, rows_series=direction)
        _heatmap(ax, g2, c2, ["Long", "Short"], TREND_ORDER, "Average P&L per trade: trade direction x trend", fig)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "No trade direction column", ha="center", va="center")

    # verdict
    ax = fig.add_subplot(gs[2, 2])
    ax.axis("off")
    cells = [(f"{v} + {t}", g1[i, j], c1[i, j]) for i, v in enumerate(VOL_ORDER) for j, t in enumerate(TREND_ORDER) if c1[i, j] >= _MIN_N]
    lines = ["Reading the charts", ""]
    single = [(r, a, n) for s in (vol, trend) for r, a, n in zip(s["regime"], s["avg_pnl_usd"], s["trades"]) if n >= _MIN_N]
    if single:
        prof = sum(1 for _, a, _ in single if a > 0)
        lines.append(f"Profitable on average in {prof} of {len(single)} single regimes (5+ trades).")
        best, worst = max(single, key=lambda t: t[1]), min(single, key=lambda t: t[1])
        lines.append(f"Best: {best[0]} ({_usd(best[1])}/trade, n={best[2]}).")
        lines.append(f"Weakest: {worst[0]} ({_usd(worst[1])}/trade, n={worst[2]}).")
    if cells:
        prof = sum(1 for _, a, _ in cells if a > 0)
        lines.append("")
        lines.append(f"Profitable in {prof} of {len(cells)} volatility+trend combinations (5+ trades).")
        losing = [f"{n} ({_usd(a)})" for n, a, _ in sorted(cells, key=lambda t: t[1]) if a <= 0]
        lines.append("Losing combos: " + (", ".join(losing) if losing else "none"))
    lines += ["", "A losing stretch in a regime that is weak", "historically is expected; one in a regime", "that is usually strong deserves a closer look.",
              "", "Regimes use only days BEFORE each trade.", "'few' = under 5 trades, treat as noise."]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=10, family="DejaVu Sans")

    plt.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    pd.concat([vol.assign(dimension="volatility"), trend.assign(dimension="trend")])[
        ["dimension", "regime", "trades", "win_rate_pct", "avg_pnl_usd", "total_pnl_usd", "profit_factor", "share_of_profit_pct"]
    ].to_csv(out_dir / f"{prefix}regime_profitability.csv", index=False)

    print("\n--- Profitability by market regime ---")
    for s, label in ((vol, "volatility"), (trend, "trend")):
        for _, r in s.iterrows():
            if r["trades"]:
                print(f"  {label:<10} {r['regime']:<11} n={int(r['trades']):>4} | WR {r['win_rate_pct']:5.1f}% | avg ${r['avg_pnl_usd']:,.2f}/trade | total ${r['total_pnl_usd']:,.0f}")
    print(f"  Chart saved: {path}")
    return path


def plot_regime_drawdown_map(df: pd.DataFrame, symbol: str, out_dir: Path, prefix: str, title_bit: str, missing: list[str]):
    path = out_dir / f"{prefix}regime_drawdown_map.png"
    tagged = df.dropna(subset=["vol_regime", "trend_regime"]).copy()
    if tagged.empty:
        return _no_regime_chart(path, symbol, "regimes during drawdowns and recoveries",
                                "No daily candles for these symbols, so trades cannot be tagged with a regime.\n"
                                "They are optional and are not included in the sample data.")
    phase = phase_labels(df).reindex(tagged.index)
    tagged["phase"] = phase
    n_decline, n_recovery = int((phase == "decline").sum()), int((phase == "recovery").sum())
    if n_decline == 0:
        return _no_regime_chart(path, symbol, "regimes during drawdowns and recoveries", "No drawdown periods in this data set.")

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle(
        f"{symbol} — what regimes do the big drawdowns happen in?{title_bit}\n"
        f"deepest-quarter drawdowns only: {n_decline} trades on the way down, {n_recovery} on the way back up",
        fontsize=14, fontweight="bold",
    )
    col_of = {"vol_regime": VOL_ORDER, "trend_regime": TREND_ORDER}
    pretty = {"vol_regime": "volatility", "trend_regime": "trend"}
    series = (("All trades", tagged, _GREY), ("Down phase", tagged[tagged["phase"] == "decline"], _RED),
              ("Recovery phase", tagged[tagged["phase"] == "recovery"], _GREEN))
    rows_out = []

    for c, (col, order) in enumerate(col_of.items()):
        # (0,c) where do the trades fall: all vs down phase vs recovery phase
        ax = axes[0, c]
        x = np.arange(len(order))
        w = 0.27
        for i, (name, sub, color) in enumerate(series):
            share = [(sub[col] == r).mean() * 100 if len(sub) else 0.0 for r in order]
            bars = ax.bar(x + (i - 1) * w, share, w, color=color, edgecolor="white", label=f"{name} (n={len(sub)})")
            for b, v in zip(bars, share):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(order)
        ax.set_ylabel("Share of trades (%)")
        ax.set_title(f"Share of trades by {pretty[col]} regime — are drawdowns concentrated in one?")
        ax.legend(fontsize=8)
        ax.margins(y=0.15)

        # (1,c) average P&L per trade in the down phase vs the recovery phase
        ax = axes[1, c]
        w = 0.38
        for i, (name, sub, color) in enumerate(series[1:]):
            avg = [float(sub.loc[sub[col] == r, "pnl"].mean()) if (sub[col] == r).any() else 0.0 for r in order]
            ns = [int((sub[col] == r).sum()) for r in order]
            bars = ax.bar(x + (i - 0.5) * w, avg, w, color=color, edgecolor="white", label=name)
            for b, v, n in zip(bars, avg, ns):
                if n:
                    ax.text(b.get_x() + b.get_width() / 2, v, f"{_usd(v)}\nn={n}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
            for r, a, n in zip(order, avg, ns):
                rows_out.append({"dimension": pretty[col], "regime": r, "phase": name, "trades": n, "avg_pnl_usd": a if n else float("nan")})
        for r in order:
            sub = tagged[tagged[col] == r]
            rows_out.append({"dimension": pretty[col], "regime": r, "phase": "All trades", "trades": int(len(sub)),
                             "avg_pnl_usd": float(sub["pnl"].mean()) if len(sub) else float("nan")})
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(order)
        ax.set_ylabel("Average P&L per trade ($)")
        ax.set_title(f"Average P&L per trade by {pretty[col]} regime: down phase vs recovery")
        ax.legend(fontsize=8)
        ax.margins(y=0.25)

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows_out).to_csv(out_dir / f"{prefix}regime_drawdown_map.csv", index=False)
    print(f"\n--- Regimes during drawdowns ---\n  {n_decline} down-phase / {n_recovery} recovery-phase trades\n  Chart saved: {path}")
    return path


# --------------------------------------------------------------------------- entry point


def plot_regime_analysis(trades_df: pd.DataFrame, symbol: str, out_dir: Path | str, title_suffix: str = "") -> dict | None:
    """Save the regime profitability chart and the regime drawdown map. Safe to call unconditionally."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = _prep(trades_df)
    if df.empty:
        return None

    slug = _slug(title_suffix)
    prefix = f"{symbol}_" + (f"{slug}_" if slug else "")
    title_bit = f" — {title_suffix}" if title_suffix else ""

    try:
        tagged, missing = tag_trades(df)
    except Exception as exc:  # no/unreadable price data must never stop the other charts
        print(f"Regime analysis: could not build regimes ({exc!r}) -- writing placeholder charts.")
        tagged, missing = df.assign(vol_regime=None, trend_regime=None), []

    return {
        "profitability_chart": plot_regime_profitability(tagged, symbol, out_dir, prefix, title_bit, missing),
        "drawdown_map_chart": plot_regime_drawdown_map(tagged, symbol, out_dir, prefix, title_bit, missing),
    }
