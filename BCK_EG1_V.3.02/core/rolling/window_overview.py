"""Cross-window performance charts and system assessment (validation layer only)."""

from __future__ import annotations

from pathlib import Path

from core.reporting import mpl_setup  # noqa: F401  (sets Agg + fast PNG before pyplot)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _overview_dir(phase_dir: Path) -> Path:
    d = phase_dir / "overview"
    d.mkdir(parents=True, exist_ok=True)
    (d / "csv").mkdir(exist_ok=True)
    (d / "charts").mkdir(exist_ok=True)
    return d


def _label_row(row: pd.Series) -> str:
    wid = int(row.get("window_id", 0))
    start = str(row.get("window_start", ""))[:10]
    return f"{wid:03d}\n{start}"


def _plot_window_bars(
    df: pd.DataFrame,
    y_col: str,
    title: str,
    ylabel: str,
    path: Path,
    *,
    ref_line: float | None = None,
    color_positive: str = "#27ae60",
    color_negative: str = "#c0392b",
) -> None:
    if df.empty or y_col not in df.columns:
        return
    labels = [_label_row(r) for _, r in df.iterrows()]
    values = df[y_col].astype(float).values
    colors = [color_positive if v >= 0 else color_negative for v in values]

    fig, ax = plt.subplots(figsize=(max(10, len(df) * 0.45), 5))
    ax.bar(range(len(values)), values, color=colors, edgecolor="white")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7, rotation=0)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="#333", linewidth=0.8)
    if ref_line is not None:
        ax.axhline(ref_line, color="#e67e22", linestyle="--", linewidth=1.2, label=f"Avg {ref_line:.2f}")
        ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _ensure_win_loss_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Backfill loss rate / avg PnL columns for older summary CSVs."""
    out = df.copy()
    if "win_rate" in out.columns and "loss_rate" not in out.columns:
        out["loss_rate"] = 1.0 - out["win_rate"].astype(float)
    for col in ("avg_win_pnl", "avg_loss_pnl"):
        if col not in out.columns:
            out[col] = 0.0
    return out


def _plot_win_loss_profile(
    df: pd.DataFrame,
    title: str,
    path: Path,
    *,
    avg_win_rate: float,
    avg_loss_rate: float,
    avg_win_pnl: float,
    avg_loss_pnl: float,
) -> None:
    if df.empty or "win_rate" not in df.columns:
        return

    df = _ensure_win_loss_columns(df)
    labels = [_label_row(r) for _, r in df.iterrows()]
    x = np.arange(len(df))
    width = 0.36

    win_rate = df["win_rate"].astype(float).values * 100.0
    loss_rate = df["loss_rate"].astype(float).values * 100.0
    avg_wins = df["avg_win_pnl"].astype(float).values
    avg_losses = df["avg_loss_pnl"].astype(float).values

    fig, (ax_rates, ax_pnl) = plt.subplots(
        2,
        1,
        figsize=(max(10, len(df) * 0.45), 8),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1.1]},
    )

    ax_rates.bar(x - width / 2, win_rate, width, label="Win rate", color="#27ae60", edgecolor="white")
    ax_rates.bar(x + width / 2, loss_rate, width, label="Loss rate", color="#c0392b", edgecolor="white")
    ax_rates.axhline(avg_win_rate * 100.0, color="#1e8449", linestyle="--", linewidth=1.1, label=f"Avg win rate {avg_win_rate:.1%}")
    ax_rates.axhline(avg_loss_rate * 100.0, color="#922b21", linestyle="--", linewidth=1.1, label=f"Avg loss rate {avg_loss_rate:.1%}")
    ax_rates.set_ylabel("Rate (%)")
    ax_rates.set_ylim(0, max(100.0, float(np.nanmax([win_rate.max(), loss_rate.max()])) * 1.08))
    ax_rates.set_title(f"{title} — win / loss rates", fontweight="bold")
    ax_rates.legend(loc="upper right", fontsize=8)
    ax_rates.grid(axis="y", alpha=0.3)

    ax_pnl.bar(x - width / 2, avg_wins, width, label="Avg win ($)", color="#27ae60", edgecolor="white")
    ax_pnl.bar(x + width / 2, avg_losses, width, label="Avg loss ($)", color="#c0392b", edgecolor="white")
    ax_pnl.axhline(avg_win_pnl, color="#1e8449", linestyle="--", linewidth=1.1, label=f"Avg win ${avg_win_pnl:,.0f}")
    ax_pnl.axhline(avg_loss_pnl, color="#922b21", linestyle="--", linewidth=1.1, label=f"Avg loss ${avg_loss_pnl:,.0f}")
    ax_pnl.axhline(0, color="#333", linewidth=0.8)
    ax_pnl.set_ylabel("Avg PnL ($)")
    ax_pnl.set_title("Avg profit vs avg loss per window", fontweight="bold")
    ax_pnl.set_xticks(x)
    ax_pnl.set_xticklabels(labels, fontsize=7)
    ax_pnl.legend(loc="upper right", fontsize=8)
    ax_pnl.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_cumulative_pnl(df: pd.DataFrame, title: str, path: Path) -> None:
    if df.empty or "net_pnl" not in df.columns:
        return
    cum = df["net_pnl"].astype(float).cumsum().values
    labels = [_label_row(r) for _, r in df.iterrows()]

    fig, ax = plt.subplots(figsize=(max(10, len(df) * 0.45), 5))
    ax.plot(range(len(cum)), cum, marker="o", linewidth=2, color="#2980b9")
    ax.fill_between(range(len(cum)), cum, 0, alpha=0.15, color="#2980b9")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Cumulative net PnL ($)")
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _compute_assessment(df: pd.DataFrame, *, symbol: str, phase: str, period: str) -> dict:
    if df.empty:
        return {
            "symbol": symbol,
            "phase": phase,
            "period": period,
            "windows_total": 0,
            "verdict": "no_data",
            "verdict_detail": "No windows completed.",
        }

    pnl = df["net_pnl"].astype(float)
    wr = df["win_rate"].astype(float)
    pf = df["profit_factor"].replace([np.inf, -np.inf], np.nan).astype(float)
    n = len(df)
    n_profit = int((pnl > 0).sum())
    pct_profit = n_profit / n if n else 0.0
    avg_pnl = float(pnl.mean())
    total_pnl = float(pnl.sum())
    avg_wr = float(wr.mean())
    avg_lr = float(df["loss_rate"].astype(float).mean()) if "loss_rate" in df.columns else float(1.0 - avg_wr)
    avg_win_pnl = float(df["avg_win_pnl"].astype(float).mean()) if "avg_win_pnl" in df.columns else 0.0
    avg_loss_pnl = float(df["avg_loss_pnl"].astype(float).mean()) if "avg_loss_pnl" in df.columns else 0.0
    avg_pf = float(pf.dropna().mean()) if pf.notna().any() else 0.0
    median_pnl = float(pnl.median())

    # Simple rule-based verdict
    if n < 3:
        verdict = "insufficient_data"
        detail = f"Only {n} window(s) — need more folds for a reliable read."
    elif pct_profit >= 0.6 and avg_pnl > 0 and avg_pf >= 1.1:
        verdict = "promising"
        detail = (
            f"{pct_profit:.0%} of windows profitable, avg PnL ${avg_pnl:,.0f}, "
            f"avg profit factor {avg_pf:.2f}."
        )
    elif pct_profit >= 0.5 and total_pnl > 0:
        verdict = "mixed_positive"
        detail = (
            f"Overall positive (${total_pnl:,.0f} total) but inconsistent — "
            f"{pct_profit:.0%} of windows profitable."
        )
    elif pct_profit < 0.4 or total_pnl < 0:
        verdict = "weak"
        detail = (
            f"{pct_profit:.0%} of windows profitable, total PnL ${total_pnl:,.0f}. "
            "Edge does not hold across windows."
        )
    else:
        verdict = "mixed"
        detail = (
            f"{pct_profit:.0%} of windows profitable, avg PnL ${avg_pnl:,.0f}. "
            "Results are inconsistent — review per-window breakdown."
        )

    return {
        "symbol": symbol,
        "phase": phase,
        "period": period,
        "windows_total": n,
        "windows_profitable": n_profit,
        "pct_windows_profitable": round(pct_profit, 4),
        "total_net_pnl": round(total_pnl, 2),
        "avg_net_pnl": round(avg_pnl, 2),
        "median_net_pnl": round(median_pnl, 2),
        "avg_win_rate": round(avg_wr, 4),
        "avg_loss_rate": round(avg_lr, 4),
        "avg_win_pnl": round(avg_win_pnl, 2),
        "avg_loss_pnl": round(avg_loss_pnl, 2),
        "avg_profit_factor": round(avg_pf, 4) if np.isfinite(avg_pf) else None,
        "verdict": verdict,
        "verdict_detail": detail,
    }


def generate_window_overview(
    phase_dir: Path,
    symbol: str,
    *,
    phase: str,
    period: str | None = None,
) -> Path | None:
    """
    Build overview CSV + charts from summary_by_window.csv.
    period: filter rows (e.g. 'in_sample', 'out_of_sample', 'full'). None = all rows.
    """
    summary_path = phase_dir / "summary_by_window.csv"
    if not summary_path.exists():
        return None

    df = pd.read_csv(summary_path)
    if df.empty:
        return None

    if period and "period" in df.columns:
        df = df[df["period"] == period].copy()

    if df.empty:
        return None

    df = df.sort_values("window_id").reset_index(drop=True)
    df = _ensure_win_loss_columns(df)
    period_label = period or "all"
    overview = _overview_dir(phase_dir)
    prefix = f"{symbol}_{phase}_{period_label}"

    assessment = _compute_assessment(df, symbol=symbol, phase=phase, period=period_label)
    pd.DataFrame([assessment]).to_csv(overview / "csv" / "system_assessment.csv", index=False)
    df.to_csv(overview / "csv" / f"window_performance_{period_label}.csv", index=False)

    charts = overview / "charts"
    _plot_window_bars(
        df,
        "net_pnl",
        f"{symbol} — Net PnL per window ({phase}, {period_label})",
        "Net PnL ($)",
        charts / f"{prefix}_pnl_by_window.png",
        ref_line=assessment["avg_net_pnl"],
    )
    _plot_window_bars(
        df,
        "win_rate",
        f"{symbol} — Win rate per window ({phase}, {period_label})",
        "Win rate",
        charts / f"{prefix}_win_rate_by_window.png",
        ref_line=assessment["avg_win_rate"],
        color_positive="#3498db",
        color_negative="#e74c3c",
    )
    _plot_win_loss_profile(
        df,
        f"{symbol} ({phase}, {period_label})",
        charts / f"{prefix}_win_loss_profile.png",
        avg_win_rate=assessment["avg_win_rate"],
        avg_loss_rate=assessment["avg_loss_rate"],
        avg_win_pnl=assessment["avg_win_pnl"],
        avg_loss_pnl=assessment["avg_loss_pnl"],
    )
    if "profit_factor" in df.columns:
        pf_df = df.copy()
        pf_df["profit_factor"] = pf_df["profit_factor"].replace([np.inf], 10.0)
        _plot_window_bars(
            pf_df,
            "profit_factor",
            f"{symbol} — Profit factor per window ({phase}, {period_label})",
            "Profit factor",
            charts / f"{prefix}_profit_factor_by_window.png",
            ref_line=1.0,
            color_positive="#8e44ad",
            color_negative="#e74c3c",
        )
    _plot_cumulative_pnl(
        df,
        f"{symbol} — Cumulative PnL across windows ({phase}, {period_label})",
        charts / f"{prefix}_cumulative_pnl.png",
    )

    print(f"  Overview saved: {overview} ({period_label})", flush=True)
    return overview


def generate_phase_overviews(phase_dir: Path, symbol: str, phase: str) -> None:
    """Generate overviews for backtest (full) or walk-forward (IS + OOS)."""
    summary_path = phase_dir / "summary_by_window.csv"
    if not summary_path.exists():
        return

    summary = pd.read_csv(summary_path)
    if summary.empty:
        return

    if phase == "backtest":
        generate_window_overview(phase_dir, symbol, phase=phase, period="full")
        if "period" not in summary.columns:
            generate_window_overview(phase_dir, symbol, phase=phase, period=None)
    elif phase == "walk_forward":
        if "period" in summary.columns:
            for p in ("in_sample", "out_of_sample"):
                if (summary["period"] == p).any():
                    generate_window_overview(phase_dir, symbol, phase=phase, period=p)
        else:
            generate_window_overview(phase_dir, symbol, phase=phase, period=None)

        # Combined verdict across OOS windows only (most important for validation)
        oos = summary[summary["period"] == "out_of_sample"] if "period" in summary.columns else summary
        if not oos.empty:
            oos_assessment = _compute_assessment(oos, symbol=symbol, phase=phase, period="out_of_sample_combined")
            existing = phase_dir / "overview" / "csv" / "system_assessment.csv"
            rows = []
            if existing.exists():
                rows = pd.read_csv(existing).to_dict("records")
            rows.append(oos_assessment)
            pd.DataFrame(rows).to_csv(phase_dir / "overview" / "csv" / "system_assessment.csv", index=False)
