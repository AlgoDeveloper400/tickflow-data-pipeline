"""FTMO analysis charts and summary CSVs -- matches the house dashboard style
established in core/reporting/trade_analysis.py and mirrored by
core/analysis/monte_carlo_plots.py (matplotlib only, dpi=150, tight_layout,
bbox_inches="tight")."""

from __future__ import annotations

from pathlib import Path

from core.reporting import mpl_setup  # noqa: F401  (sets Agg + fast PNG before pyplot)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.analysis.ftmo_rules import FtmoConfig
from core.reporting.money_format import abbrev_money, full_money
from core.analysis.ftmo_simulator import (
    BREACH_INACTIVITY,
    BREACH_LOSS_LIMIT,
    OUTCOME_PASSED,
    DayBlocks,
    FunnelResult,
    PayoutResult,
    simulate_funded_payouts,
    simulate_funnel,
)

_PASS_COLOR = "#27ae60"
_FAIL_COLOR = "#c0392b"
_GAVE_UP_COLOR = "#7f8c8d"
_TIMEOUT_COLOR = "#f39c12"
_PAYOUT_COLOR = "#2980b9"
_REAL_LINE_COLOR = "#c0392b"
_BAND_COLOR = "#16a085"

_N_SAMPLE_PATHS = 150

# The horizons the user asked to see "the bigger picture" at, in calendar months.
_REPORT_HORIZONS_MONTHS = [1, 3, 6, 12]


def _slug(suffix: str) -> str:
    return suffix.replace(" ", "_").replace("-", "_").lower() if suffix else ""


def _prefix(label: str, title_suffix: str) -> str:
    slug = _slug(title_suffix)
    return f"{label}_" + (f"{slug}_" if slug else "")


def _fmt_usd(x: float) -> str:
    """$214.35K / $1.10M / $2.35B -- see core/reporting/money_format.py."""
    return abbrev_money(x)


def plot_funnel_overview(
    funnel: FunnelResult, cfg: FtmoConfig, label: str, out_dir: Path, title_suffix: str = ""
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = funnel.n_traders
    n_reached_s2 = int(funnel.ever_reached_stage2.sum())
    n_funded = int(funnel.funded.sum())
    n_gave_up = int(funnel.gave_up.sum())

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    title_bit = f" — {title_suffix}" if title_suffix else ""
    fig.suptitle(
        f"{label} — FTMO Challenge funnel{title_bit} (pass rate is the same at every account size -- see report)",
        fontsize=13, fontweight="bold",
    )

    ax = axes[0]
    stages = ["Started\n(Stage 1)", "Ever passed\nStage 1", "Funded\n(passed Stage 2)", "Gave up\n(never funded)"]
    counts = [n, n_reached_s2, n_funded, n_gave_up]
    colors = ["#34495e", "#2980b9", _PASS_COLOR, _GAVE_UP_COLOR]
    bars = ax.bar(stages, counts, color=colors, edgecolor="white")
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{c:,}\n({c / n:.1%})",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel(f"Simulated traders (n={n:,})")
    ax.set_title(f"Outcome after up to {cfg.max_challenge_attempts} challenge purchases each")

    ax = axes[1]
    attempts_funded = funnel.challenge_attempts[funnel.funded]
    if attempts_funded.size > 0:
        n_bins = min(cfg.max_challenge_attempts, max(5, int(attempts_funded.max())))
        bins = np.arange(1, n_bins + 2) - 0.5
        ax.hist(attempts_funded, bins=bins, color=_PASS_COLOR, edgecolor="white", alpha=0.85)
        mean_a = float(attempts_funded.mean())
        median_a = float(np.median(attempts_funded))
        ax.axvline(mean_a, color=_REAL_LINE_COLOR, linestyle="--", linewidth=2, label=f"Mean: {mean_a:.1f}")
        ax.axvline(median_a, color="#34495e", linestyle=":", linewidth=2, label=f"Median: {median_a:.0f}")
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, "No simulated trader got funded", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Challenge purchases needed to get funded")
    ax.set_ylabel("How many funded traders")
    ax.set_title("Average accounts taken to pass (funded traders only)")

    plt.tight_layout()
    path = out_dir / f"{_prefix(label, title_suffix)}ftmo_funnel.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"FTMO funnel chart saved to {path}")
    return path


def plot_payout_overview(
    payout_by_size: dict[float, PayoutResult], cfg: FtmoConfig, label: str, out_dir: Path, title_suffix: str = ""
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sizes = sorted(payout_by_size.keys())
    n_sizes = len(sizes)
    n_cols = 2 if n_sizes > 1 else 1
    n_rows = (n_sizes + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.5 * n_cols, 5.5 * n_rows), squeeze=False)
    title_bit = f" — {title_suffix}" if title_suffix else ""
    fig.suptitle(
        f"{label} — theoretical payouts once funded{title_bit} "
        f"({cfg.funded.profit_split_pct:.0f}% split, ~{cfg.funded.payout_interval_trading_days} trading-day cycles, "
        f"gross of any challenge fees)",
        fontsize=13, fontweight="bold",
    )

    for i, size in enumerate(sizes):
        ax = axes[i // n_cols][i % n_cols]
        res = payout_by_size[size]
        n_bins = min(40, max(10, res.n_accounts // 30))
        ax.hist(res.total_payout_usd, bins=n_bins, color=_PAYOUT_COLOR, edgecolor="white", alpha=0.85)
        mean_payout = float(res.total_payout_usd.mean())
        ax.axvline(mean_payout, color=_REAL_LINE_COLOR, linestyle="--", linewidth=2)
        breach_rate = float(res.breached.mean())
        mean_cycles = float(res.cycles_survived.mean())
        ax.text(
            0.98, 0.95,
            f"Mean payout: {_fmt_usd(mean_payout)}\nMean cycles survived: {mean_cycles:.1f} / {cfg.funded.max_payout_cycles}\n"
            f"Account blown before horizon: {breach_rate:.1%}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, fontweight="bold",
        )
        ax.set_title(f"{abbrev_money(size, strip_zeros=True)} funded account")
        ax.set_xlabel("Total payout received ($)")
        ax.set_ylabel("How many simulated accounts")

    for j in range(n_sizes, n_rows * n_cols):
        axes[j // n_cols][j % n_cols].axis("off")

    plt.tight_layout()
    path = out_dir / f"{_prefix(label, title_suffix)}ftmo_payout_distributions.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"FTMO payout distribution chart saved to {path}")
    return path


def plot_payout_summary_bars(
    payout_by_size: dict[float, PayoutResult], cfg: FtmoConfig, label: str, out_dir: Path, title_suffix: str = ""
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sizes = sorted(payout_by_size.keys())
    labels = [abbrev_money(s, strip_zeros=True) for s in sizes]
    mean_payout = [float(payout_by_size[s].total_payout_usd.mean()) for s in sizes]
    mean_cycles = [float(payout_by_size[s].cycles_survived.mean()) for s in sizes]
    survival_rate = [1.0 - float(payout_by_size[s].breached.mean()) for s in sizes]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    title_bit = f" — {title_suffix}" if title_suffix else ""
    fig.suptitle(f"{label} — funded-account outcomes by account size{title_bit}", fontsize=13, fontweight="bold")

    ax = axes[0]
    bars = ax.bar(labels, mean_payout, color=_PAYOUT_COLOR, edgecolor="white")
    for bar, v in zip(bars, mean_payout):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), _fmt_usd(v), ha="center", va="bottom", fontsize=9)
    ax.set_title("Average total payout received")
    ax.set_ylabel("$")

    ax = axes[1]
    bars = ax.bar(labels, mean_cycles, color="#8e44ad", edgecolor="white")
    for bar, v in zip(bars, mean_cycles):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(cfg.funded.max_payout_cycles, color="#34495e", linestyle=":", linewidth=1.3,
               label=f"Full horizon ({cfg.funded.max_payout_cycles} cycles)")
    ax.legend(fontsize=8)
    ax.set_title("Average payout cycles survived")
    ax.set_ylabel("Cycles")

    ax = axes[2]
    bars = ax.bar(labels, [v * 100 for v in survival_rate], color=_PASS_COLOR, edgecolor="white")
    for bar, v in zip(bars, survival_rate):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{v:.0%}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_title(f"Survived the full {cfg.funded.max_payout_cycles}-cycle horizon")
    ax.set_ylabel("% of funded accounts")

    plt.tight_layout()
    path = out_dir / f"{_prefix(label, title_suffix)}ftmo_payout_by_account_size.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"FTMO payout-by-size chart saved to {path}")
    return path


def _cumulative_payout_horizons(res: PayoutResult, cfg: FtmoConfig) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    """From per-cycle payout history, returns (months_elapsed, mean_cumulative_curve,
    {horizon_months: mean_cumulative_payout_at_that_point}). Every simulated
    account contributes at every horizon -- one that breached early just
    keeps contributing its frozen (no longer growing) cumulative total, which
    is the correct, honest answer to "what would I have on average by month
    N," breaches included."""
    assert res.payout_by_cycle is not None
    cumulative = np.cumsum(res.payout_by_cycle, axis=1)  # (n_sims, max_payout_cycles)
    months_per_cycle = cfg.funded.payout_interval_calendar_days / 30.0  # 30-day month, a standard approximation
    months_elapsed = (np.arange(1, cfg.funded.max_payout_cycles + 1)) * months_per_cycle
    mean_curve = cumulative.mean(axis=0)

    horizons = {}
    for h in _REPORT_HORIZONS_MONTHS:
        idx = int(np.argmin(np.abs(months_elapsed - h)))
        horizons[h] = float(mean_curve[idx])
    return months_elapsed, cumulative, horizons


def plot_payout_over_time(
    payout_by_size: dict[float, PayoutResult], cfg: FtmoConfig, label: str, out_dir: Path, title_suffix: str = ""
) -> Path:
    """The "bigger picture across multiple time periods" the user asked for:
    average CUMULATIVE payout received by 1/3/6/12 months in, not just the
    single end-of-horizon total -- so a strategy that pays well early but
    breaches often (or vice versa) shows its real shape over time, not one
    flattened number."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sizes = sorted(payout_by_size.keys())
    n_sizes = len(sizes)
    n_cols = 2 if n_sizes > 1 else 1
    n_rows = (n_sizes + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8.5 * n_cols, 5.5 * n_rows), squeeze=False)
    title_bit = f" — {title_suffix}" if title_suffix else ""
    fig.suptitle(f"{label} — average payout over time{title_bit}", fontsize=13, fontweight="bold")

    for i, size in enumerate(sizes):
        ax = axes[i // n_cols][i % n_cols]
        res = payout_by_size[size]
        months_elapsed, cumulative, horizons = _cumulative_payout_horizons(res, cfg)

        p5, p50, p95 = np.percentile(cumulative, [5, 50, 95], axis=0)
        mean_curve = cumulative.mean(axis=0)
        ax.fill_between(months_elapsed, p5, p95, color=_BAND_COLOR, alpha=0.18, label="5th-95th pct")
        ax.plot(months_elapsed, p50, color=_BAND_COLOR, linewidth=1.3, linestyle="--", label="Median")
        ax.plot(months_elapsed, mean_curve, color=_REAL_LINE_COLOR, linewidth=2.2, label="Mean (all accounts, breaches included)")

        for h, v in horizons.items():
            idx = int(np.argmin(np.abs(months_elapsed - h)))
            ax.scatter([months_elapsed[idx]], [v], color="#2c3e50", zorder=5, s=28)
            ax.annotate(
                f"{h}mo: {_fmt_usd(v)}", (months_elapsed[idx], v), textcoords="offset points", xytext=(6, 8),
                fontsize=8.5, fontweight="bold", color="#2c3e50",
            )

        ax.set_title(f"{abbrev_money(size, strip_zeros=True)} funded account")
        ax.set_xlabel("Months elapsed")
        ax.set_ylabel("Cumulative payout received ($)")
        ax.legend(fontsize=8, loc="upper left")

    for j in range(n_sizes, n_rows * n_cols):
        axes[j // n_cols][j % n_cols].axis("off")

    plt.tight_layout()
    path = out_dir / f"{_prefix(label, title_suffix)}ftmo_payout_over_time.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"FTMO payout-over-time chart saved to {path}")
    return path


def plot_funded_equity_fan(
    blocks: DayBlocks,
    cfg: FtmoConfig,
    account_size: float,
    rng: np.random.Generator,
    label: str,
    out_dir: Path,
    title_suffix: str = "",
) -> Path:
    """Samples a handful of funded-account equity paths (full day-by-day
    balance, including the sawtooth from payout sweeps) for one account size,
    against the static total-loss floor -- the single most explanatory chart
    in this report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_sample = min(_N_SAMPLE_PATHS, cfg.n_sims)
    sample = simulate_funded_payouts(
        blocks, rng, n_sample, account_size, cfg.funded, cfg.max_inactivity_calendar_days, record_path=True
    )
    path = sample.balance_path
    assert path is not None
    trade_n = np.arange(path.shape[1])

    fig, ax = plt.subplots(figsize=(13, 7))
    cmap = plt.get_cmap("turbo")
    colors = cmap(np.linspace(0.05, 0.95, path.shape[0]))
    for color, row in zip(colors, path):
        ax.plot(trade_n, row, color=color, alpha=0.5, linewidth=1.0, zorder=1)

    p5, p50, p95 = np.nanpercentile(path, [5, 50, 95], axis=0)
    ax.plot(trade_n, p50, color="#2c3e50", linewidth=2.2, linestyle="--", zorder=5, label="Median simulated")
    ax.plot(trade_n, p5, color="#2c3e50", linewidth=1.2, linestyle=":", zorder=5, label="5th / 95th pct")
    ax.plot(trade_n, p95, color="#2c3e50", linewidth=1.2, linestyle=":", zorder=5)

    total_floor = account_size * (1.0 - cfg.funded.max_total_loss_pct / 100.0)
    ax.axhline(total_floor, color=_FAIL_COLOR, linewidth=1.6, linestyle="-.",
               label=f"Static total-loss floor ({cfg.funded.max_total_loss_pct:.0f}%)")
    ax.axhline(account_size, color="#7f8c8d", linewidth=1.0, linestyle="-", label="Starting balance")

    title_bit = f" — {title_suffix}" if title_suffix else ""
    ax.set_title(
        f"{label} — {abbrev_money(account_size, strip_zeros=True)} funded account, {n_sample} sample paths over "
        f"{cfg.funded.max_payout_cycles} payout cycles{title_bit}"
    )
    ax.set_xlabel("Trading day (payout swept every "
                  f"{cfg.funded.payout_interval_trading_days} days -- the sawtooth drops)")
    ax.set_ylabel("Account balance ($)")
    ax.legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    path_out = out_dir / f"{_prefix(label, title_suffix)}ftmo_funded_equity_{int(account_size)}.png"
    fig.savefig(path_out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"FTMO funded-equity fan chart ({abbrev_money(account_size, strip_zeros=True)}) saved to {path_out}")
    return path_out


# --------------------------------------------------------------------------- drawdown per stage
#
# "How deep does the account go while we are in Stage 1 / Stage 2 / a payout cycle?" -- the numbers to
# plan risk around. Three depths per attempt (all taken at each day's WORST point, so a breaching day
# counts at full depth), each next to the FTMO limit it is measured against:
#   dip below start : deepest the balance went under the starting balance -- the 10% total-loss floor
#   peak-to-trough  : deepest fall from the running high (closed-day highs; intraday highs are unknown)
#   worst day       : biggest single-day drop from that day's start -- the 5% daily limit
# Percentages are identical at every account size (every FTMO rule is a % of the starting balance), so
# the four funded simulations are pooled for the percentages and only the dollar table uses the sizes.

_DD_METRICS = [
    ("dip_below_start", "Deepest dip below the starting balance", "max_dd_from_start", "cycle_dd_floor", "max_total_loss_pct"),
    ("peak_to_trough", "Deepest peak-to-trough drawdown", "max_dd_peak", "cycle_dd_peak", None),
    ("worst_day", "Worst single-day drop", "max_day_loss", "cycle_dd_day", "max_daily_loss_pct"),
]
_STAGE_COLORS = {"Stage 1": "#2980b9", "Stage 2": "#8e44ad", "Funded cycle": "#16a085"}


def _dd_groups(funnel: FunnelResult, payout_by_size: dict[float, PayoutResult]) -> list[dict]:
    """The groups the charts compare. Each: name, stage, survived (True = passed / completed), n, one
    array per depth metric, and days_taken for the stages."""
    groups: list[dict] = []
    for stage, dd in (("Stage 1", funnel.stage1_dd), ("Stage 2", funnel.stage2_dd)):
        if dd is None or dd.outcome.size == 0:
            continue
        passed = dd.outcome == OUTCOME_PASSED
        for tag, mask in (("passed", passed), ("all attempts", np.ones_like(passed))):
            groups.append({
                "name": f"{stage} — {tag}", "stage": stage, "survived": tag == "passed", "n": int(mask.sum()),
                "days": dd.days_taken[mask],
                **{key: getattr(dd, attr)[mask] for key, _, attr, _, _ in _DD_METRICS},
            })
    results = [r for r in payout_by_size.values() if r.cycle_ran is not None]
    if results:
        ran = [r.cycle_ran for r in results]
        completed = [r.cycle_ran & (np.arange(r.cycle_ran.shape[1])[None, :] < r.cycles_survived[:, None]) for r in results]
        for tag, masks in (("survived", completed), ("all cycles", ran)):
            groups.append({
                "name": f"Funded cycle — {tag}", "stage": "Funded cycle", "survived": tag == "survived",
                "n": int(sum(m.sum() for m in masks)), "days": None,
                **{key: np.concatenate([getattr(r, cyc)[m] for r, m in zip(results, masks)]) for key, _, _, cyc, _ in _DD_METRICS},
            })
    return [g for g in groups if g["n"] > 0]


def _stat(a: np.ndarray, fn) -> float:
    return float(fn(a)) if a.size else float("nan")


def stage_drawdown_table(funnel: FunnelResult, payout_by_size: dict[float, PayoutResult], cfg: FtmoConfig) -> pd.DataFrame:
    """One row per group with mean / median / 95th percentile / worst of every depth (in % of the starting
    balance, or of the running peak for peak-to-trough) plus dollar columns per configured account size."""
    rows = []
    for g in _dd_groups(funnel, payout_by_size):
        row = {"group": g["name"], "n": g["n"]}
        if g["days"] is not None:
            row["avg_trading_days"] = _stat(g["days"], np.mean)
        for key, _, _, _, _ in _DD_METRICS:
            a = g[key] * 100.0
            row[f"{key}_mean_pct"] = _stat(a, np.mean)
            row[f"{key}_median_pct"] = _stat(a, np.median)
            row[f"{key}_p95_pct"] = _stat(a, lambda x: np.percentile(x, 95))
            row[f"{key}_max_pct"] = _stat(a, np.max)
        for size in cfg.account_sizes:
            for key in ("dip_below_start", "worst_day"):
                row[f"{key}_mean_usd_{int(size)}"] = row[f"{key}_mean_pct"] / 100.0 * size
                row[f"{key}_p95_usd_{int(size)}"] = row[f"{key}_p95_pct"] / 100.0 * size
        rows.append(row)
    return pd.DataFrame(rows)


def _esc(text: str) -> str:
    """Matplotlib reads a pair of bare $ signs as math mode."""
    return text.replace("$", "\\$")


def plot_stage_drawdowns(
    funnel: FunnelResult, payout_by_size: dict[float, PayoutResult], cfg: FtmoConfig,
    label: str, out_dir: Path, title_suffix: str = "",
) -> Path | None:
    table = stage_drawdown_table(funnel, payout_by_size, cfg)
    groups = _dd_groups(funnel, payout_by_size)
    if table.empty:
        return None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    title_bit = f" — {title_suffix}" if title_suffix else ""
    fig.suptitle(f"{label} — how deep the account goes in each FTMO stage{title_bit}", fontsize=14, fontweight="bold")
    names = [g["name"].replace(" — ", "\n") for g in groups]
    x = np.arange(len(groups))
    limits = {"max_total_loss_pct": cfg.stage1.max_total_loss_pct, "max_daily_loss_pct": cfg.stage1.max_daily_loss_pct}

    # row 1: one panel per depth -- bar = average, triangle = 95th percentile, dashed = FTMO limit
    for col, (key, title, _, _, limit_name) in enumerate(_DD_METRICS):
        ax = axes[0, col]
        means = [float(np.mean(g[key]) * 100.0) if g[key].size else 0.0 for g in groups]
        p95 = [float(np.percentile(g[key], 95) * 100.0) if g[key].size else 0.0 for g in groups]
        bars = ax.bar(x, means, color=[_STAGE_COLORS[g["stage"]] for g in groups], edgecolor="white")
        for b, g in zip(bars, groups):
            if not g["survived"]:
                b.set_alpha(0.45)
                b.set_hatch("//")
        ax.scatter(x, p95, marker="v", color="#2c3e50", zorder=3, label="95th percentile")
        for xi, m, q in zip(x, means, p95):
            ax.annotate(f"{m:.2f}%\n(p95 {q:.2f}%)", (xi, max(m, q)), xytext=(0, 9), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
        if limit_name:
            lim = limits[limit_name]
            if lim <= 3.0 * max(p95 + means):
                ax.axhline(lim, color=_FAIL_COLOR, linestyle="--", linewidth=1.4, label=f"FTMO limit {lim:g}%")
            else:  # far above the data: drawing it would flatten every bar, so just say where it is
                ax.plot([], [], color=_FAIL_COLOR, linestyle="--", label=f"FTMO limit {lim:g}% (far above, off the chart)")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylabel("% of the running high" if key == "peak_to_trough" else "% of starting balance")
        ax.set_title(title)
        top = max(p95 + means)
        if limit_name and limits[limit_name] <= 3.0 * top:
            top = max(top, limits[limit_name])
        ax.set_ylim(0, top * 1.35)  # headroom for the value labels
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)

    # (1,0) funded: how deep each payout cycle goes, by cycle number
    ax = axes[1, 0]
    results = [r for r in payout_by_size.values() if r.cycle_ran is not None]
    if results:
        n_cycles = results[0].cycle_ran.shape[1]
        cyc_mean, cyc_p95, cyc_n = [], [], []
        for c in range(n_cycles):
            vals = np.concatenate([r.cycle_dd_floor[r.cycle_ran[:, c], c] for r in results]) * 100.0
            cyc_n.append(vals.size)
            cyc_mean.append(float(vals.mean()) if vals.size else np.nan)
            cyc_p95.append(float(np.percentile(vals, 95)) if vals.size else np.nan)
        cx = np.arange(1, n_cycles + 1)
        ax.plot(cx, cyc_mean, color=_STAGE_COLORS["Funded cycle"], marker="o", markersize=3, label="Average")
        ax.plot(cx, cyc_p95, color="#2c3e50", marker="v", markersize=3, linestyle="--", label="95th percentile")
        lim = cfg.funded.max_total_loss_pct
        if lim <= 3.0 * float(np.nanmax(cyc_p95)):
            ax.axhline(lim, color=_FAIL_COLOR, linestyle="--", linewidth=1.4, label=f"FTMO limit {lim:g}%")
        else:
            ax.plot([], [], color=_FAIL_COLOR, linestyle="--", label=f"FTMO limit {lim:g}% (far above, off the chart)")
        ax.set_xlabel(f"Payout cycle (each ~{cfg.funded.payout_interval_calendar_days:g} calendar days)\n"
                      f"accounts still alive: {cyc_n[0]:,} at cycle 1, {cyc_n[-1]:,} at cycle {n_cycles}")
        ax.set_ylabel("Deepest dip below account size (%)")
        ax.set_title("Funded account: depth of each payout cycle")
        ax.legend(fontsize=8)
        ax.margins(y=0.2)
        ax.set_ylim(bottom=0)
    else:
        ax.axis("off")

    # (1,1) how deep a PASSING Stage 1 / Stage 2 attempt gets
    ax = axes[1, 1]
    drew = False
    passed_groups = [g for g in groups if g["survived"] and g["stage"] in ("Stage 1", "Stage 2") and g["dip_below_start"].size]
    top = max((float(np.percentile(g["dip_below_start"] * 100.0, 99)) for g in passed_groups), default=1.0)
    x_max = min(cfg.stage1.max_total_loss_pct, max(0.5, top * 1.3))  # zoom to where the data is, never past the limit
    for g in passed_groups:
        vals = g["dip_below_start"] * 100.0
        ax.hist(np.clip(vals, 0, x_max), bins=np.linspace(0, x_max, 31), alpha=0.55, color=_STAGE_COLORS[g["stage"]],
                edgecolor="white", label=f"{g['stage']} passed (avg {vals.mean():.2f}%)")
        ax.axvline(vals.mean(), color=_STAGE_COLORS[g["stage"]], linestyle="--", linewidth=1.6)
        drew = True
    if drew:
        if x_max >= cfg.stage1.max_total_loss_pct:
            ax.axvline(cfg.stage1.max_total_loss_pct, color=_FAIL_COLOR, linestyle="--", linewidth=1.4)
        ax.set_xlim(0, x_max)
        ax.set_xlabel("Deepest dip below the starting balance in a passing attempt (%)"
                      + ("" if x_max >= cfg.stage1.max_total_loss_pct else f"\n(zoomed in: the FTMO limit is {cfg.stage1.max_total_loss_pct:g}%)"))
        ax.set_ylabel("Number of passing attempts")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No passing attempts", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("What a successful Challenge / Verification looks like")

    # (1,2) the dollar view per account size
    ax = axes[1, 2]
    ax.axis("off")
    cell_text = [
        [_esc(f"{_fmt_usd(r[f'dip_below_start_mean_usd_{int(sz)}'])} ({_fmt_usd(r[f'dip_below_start_p95_usd_{int(sz)}'])})")
         for sz in cfg.account_sizes]
        for _, r in table.iterrows()
    ]
    tb = ax.table(cellText=cell_text, rowLabels=[n.replace("\n", " ") for n in names],
                  colLabels=[_esc(abbrev_money(sz, strip_zeros=True)) for sz in cfg.account_sizes], loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1, 1.7)
    ax.set_title("Deepest dip below the starting balance in dollars\naverage (95th percentile)", fontsize=11)

    fig.text(0.5, 0.005,
             "Bars = average, triangles = 95th percentile, hatched = every attempt/cycle including the ones that breached. "
             "Depths are measured at each day's worst point. Percentages are the same at every account size.",
             ha="center", fontsize=9, style="italic")
    plt.tight_layout(rect=(0, 0.02, 1, 0.96))
    path = out_dir / f"{_prefix(label, title_suffix)}ftmo_stage_drawdowns.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    table.to_csv(out_dir / f"{_prefix(label, title_suffix)}ftmo_stage_drawdowns.csv", index=False)

    print("  Drawdown per stage (average deepest dip below start / worst day, % of start):")
    for _, r in table.iterrows():
        print(f"    {r['group']:<28} n={int(r['n']):>7,} | dip {r['dip_below_start_mean_pct']:.2f}% (p95 {r['dip_below_start_p95_pct']:.2f}%)"
              f" | worst day {r['worst_day_mean_pct']:.2f}% (p95 {r['worst_day_p95_pct']:.2f}%)")
    print(f"FTMO stage drawdown chart saved to {path}")
    return path


def write_ftmo_summary_csv(
    funnel: FunnelResult,
    payout_by_size: dict[float, PayoutResult],
    cfg: FtmoConfig,
    label: str,
    out_dir: Path,
    title_suffix: str = "",
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = funnel.n_traders
    funnel_row = {
        "n_simulated_traders": n,
        "stage1_pass_rate": float(funnel.ever_reached_stage2.mean()),
        "funded_rate": float(funnel.funded.mean()),
        "gave_up_rate": float(funnel.gave_up.mean()),
        "avg_challenge_attempts_to_get_funded": float(funnel.challenge_attempts[funnel.funded].mean())
        if funnel.funded.any() else float("nan"),
        "median_challenge_attempts_to_get_funded": float(np.median(funnel.challenge_attempts[funnel.funded]))
        if funnel.funded.any() else float("nan"),
        "stage_inactivity_rate": float(funnel.stage_attempts_inactivity / funnel.stage_attempts_total)
        if funnel.stage_attempts_total > 0 else float("nan"),
        "_comment": "Stage1/Stage2 pass rates are identical at every account size (percentage-based rules) -- "
        "only the payout rows below differ by size. stage_inactivity_rate is the fraction of every Stage 1/2 "
        "attempt (not just failed ones) that ended by hitting the 60-calendar-day no-trade rule rather than a "
        "loss-limit breach or the profit target.",
    }

    rows = []
    for size in sorted(payout_by_size.keys()):
        res = payout_by_size[size]
        row = {
            "account_size_usd": size,
            **funnel_row,
            "avg_total_payout_usd": float(res.total_payout_usd.mean()),
            "median_total_payout_usd": float(np.median(res.total_payout_usd)),
            "p5_total_payout_usd": float(np.percentile(res.total_payout_usd, 5)),
            "p95_total_payout_usd": float(np.percentile(res.total_payout_usd, 95)),
            "avg_payout_cycles_survived": float(res.cycles_survived.mean()),
            "breach_rate_within_horizon": float(res.breached.mean()),
            "loss_limit_breach_rate": float((res.breach_reason == BREACH_LOSS_LIMIT).mean()),
            "inactivity_breach_rate": float((res.breach_reason == BREACH_INACTIVITY).mean()),
            "survived_full_horizon_rate": float((~res.breached).mean()),
        }
        if res.payout_by_cycle is not None:
            _, _, horizons = _cumulative_payout_horizons(res, cfg)
            for h, v in horizons.items():
                row[f"avg_cumulative_payout_usd_at_{h}mo"] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    path = out_dir / f"{_prefix(label, title_suffix)}ftmo_summary.csv"
    df.to_csv(path, index=False)
    print(f"FTMO summary CSV saved to {path}")
    return path


def run_ftmo_for_phase(
    blocks: DayBlocks,
    label: str,
    out_dir: Path,
    cfg: FtmoConfig,
    title_suffix: str = "",
    equity_trades=None,
    initial_capital: float | None = None,
    window_id_col: str | None = None,
) -> None:
    """Runs the full funnel + per-account-size payout simulation and writes
    every chart/CSV for one phase (in-sample/backtest or out-of-sample).

    equity_trades (+ initial_capital, window_id_col) add the equity-aware risk analysis (ftmo_equity.py): the
    portfolio's live equity against the daily/total limits, profit-then-reversal episodes, and a closed-vs-equity
    Monte Carlo comparison. Purely additive -- the outputs above are unchanged, and a failure there never loses them."""
    rng = np.random.default_rng(cfg.seed)

    print(
        f"\n--- FTMO ({label}{' — ' + title_suffix if title_suffix else ''}, "
        f"{blocks.n_days} real trading days, {blocks.n_trades} real trades, "
        f"{cfg.n_sims} simulated traders{f', seed={cfg.seed}' if cfg.seed is not None else ''}) ---"
    )

    funnel = simulate_funnel(blocks, rng, cfg.n_sims, cfg, record_drawdown=True)
    print(f"  Stage 1 pass rate (per attempt basis, all sizes): {funnel.ever_reached_stage2.mean():.1%}")
    print(f"  Funded rate (within {cfg.max_challenge_attempts} challenge purchases): {funnel.funded.mean():.1%}")
    if funnel.funded.any():
        print(f"  Avg challenge purchases needed to get funded: {funnel.challenge_attempts[funnel.funded].mean():.1f}")

    payout_by_size: dict[float, PayoutResult] = {}
    for size in cfg.account_sizes:
        res = simulate_funded_payouts(
            blocks, rng, cfg.n_sims, size, cfg.funded, cfg.max_inactivity_calendar_days, record_payout_history=True,
            record_drawdown=True,
        )
        payout_by_size[size] = res
        n_inactive = int((res.breach_reason == BREACH_INACTIVITY).sum())
        inactivity_note = f", {n_inactive} from inactivity" if n_inactive > 0 else ""
        print(f"  {abbrev_money(size, strip_zeros=True)}: avg payout {full_money(res.total_payout_usd.mean(), 0)} "
              f"({abbrev_money(res.total_payout_usd.mean())}), "
              f"avg cycles {res.cycles_survived.mean():.1f}, breach rate {res.breached.mean():.1%}{inactivity_note}")

    plot_funnel_overview(funnel, cfg, label, out_dir, title_suffix)
    plot_payout_overview(payout_by_size, cfg, label, out_dir, title_suffix)
    plot_payout_summary_bars(payout_by_size, cfg, label, out_dir, title_suffix)
    plot_payout_over_time(payout_by_size, cfg, label, out_dir, title_suffix)
    plot_stage_drawdowns(funnel, payout_by_size, cfg, label, out_dir, title_suffix)
    for size in cfg.account_sizes:
        plot_funded_equity_fan(blocks, cfg, size, rng, label, out_dir, title_suffix)
    write_ftmo_summary_csv(funnel, payout_by_size, cfg, label, out_dir, title_suffix)

    if equity_trades is not None and initial_capital:
        try:
            from core.analysis.ftmo_equity import run_equity_risk
            run_equity_risk(equity_trades, initial_capital, cfg, label, out_dir, title_suffix, window_id_col)
        except Exception as exc:  # noqa: BLE001 -- additive analysis: report it, keep every other FTMO output
            print(f"  Equity-aware analysis failed ({type(exc).__name__}: {exc}) -- the rest of the FTMO outputs are unaffected.")
