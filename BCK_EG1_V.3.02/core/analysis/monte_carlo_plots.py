"""Monte Carlo charts and summary CSV — matches the house dashboard style
established in core/reporting/trade_analysis.py (matplotlib only, dpi=150,
tight_layout, bbox_inches="tight", green/red/blue/purple color convention).
"""

from __future__ import annotations

from pathlib import Path

from core.reporting import mpl_setup  # noqa: F401  (sets Agg + fast PNG before pyplot)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.analysis.monte_carlo import (
    MCRealValues,
    MCResult,
    percentile_summary,
    run_bootstrap,
    run_shuffle,
)

# "Actual backtest" is always red, everywhere in this module, so it reads as
# one consistent signal regardless of which panel/color scheme surrounds it.
_REAL_COLOR = "#c0392b"

_BOOT_COLOR = "#2980b9"  # blue — bootstrap fan panel + max-drawdown histogram
_SHUFFLE_COLOR = "#8e44ad"  # purple — shuffle fan panel + max-drawdown histogram
_RETURN_COLOR = "#27ae60"  # green — total return histogram
_SHARPE_COLOR = "#16a085"  # teal — Sharpe histogram
_PF_COLOR = "#f39c12"  # amber — profit factor histogram
_N_SAMPLE_PATHS = 150


def _slug(suffix: str) -> str:
    return suffix.replace(" ", "_").replace("-", "_").lower() if suffix else ""


def _prefix(label: str, title_suffix: str) -> str:
    slug = _slug(title_suffix)
    return f"{label}_" + (f"{slug}_" if slug else "")


def _fan_panel(
    ax, equity_matrix: np.ndarray, real_equity: np.ndarray, title: str, rng: np.random.Generator, band_color: str
) -> None:
    n_sims = equity_matrix.shape[0]
    trade_n = np.arange(equity_matrix.shape[1])

    # Each sampled path gets its own color from a vivid colormap, drawn
    # first/bottom layer, so individual paths are actually distinguishable
    # from one another rather than blurring into one flat-colored haze.
    sample_idx = rng.choice(n_sims, size=min(_N_SAMPLE_PATHS, n_sims), replace=False)
    cmap = plt.get_cmap("turbo")
    path_colors = cmap(np.linspace(0.05, 0.95, len(sample_idx)))
    for color, i in zip(path_colors, sample_idx):
        ax.plot(trade_n, equity_matrix[i], color=color, alpha=0.55, linewidth=1.0, zorder=1)

    # Percentile boundaries as outlines (not a filled band) so they don't
    # wash out the colorful paths underneath.
    p5, p50, p95 = np.percentile(equity_matrix, [5, 50, 95], axis=0)
    ax.plot(trade_n, p5, color=band_color, linewidth=1.3, linestyle=":", alpha=0.9, zorder=5, label="5th pct")
    ax.plot(trade_n, p95, color=band_color, linewidth=1.3, linestyle=":", alpha=0.9, zorder=5, label="95th pct")
    ax.plot(trade_n, p50, color=band_color, linewidth=2.2, linestyle="--", zorder=6, label="Median simulated")

    real_n = np.arange(len(real_equity))
    ax.plot(real_n, real_equity, color=_REAL_COLOR, linewidth=2.8, label="Actual backtest", zorder=10)

    ax.set_title(title)
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Capital ($)")
    ax.legend(fontsize=7, loc="upper left")


def plot_mc_fan(
    real: MCRealValues,
    boot: MCResult,
    shuf: MCResult,
    label: str,
    out_dir: Path,
    rng: np.random.Generator,
    title_suffix: str = "",
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    title_bit = f" — {title_suffix}" if title_suffix else ""
    fig.suptitle(f"{label} — Monte Carlo equity paths{title_bit}", fontsize=14, fontweight="bold")

    _fan_panel(axes[0], boot.equity_matrix, real.equity, "Bootstrap (resample with replacement)", rng, _BOOT_COLOR)
    _fan_panel(axes[1], shuf.equity_matrix, real.equity, "Shuffle (reordered, same trades)", rng, _SHUFFLE_COLOR)

    plt.tight_layout()
    path = out_dir / f"{_prefix(label, title_suffix)}monte_carlo_fan.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Monte Carlo fan chart saved to {path}")
    return path


def _hist_panel(
    ax, sim_values: np.ndarray, real_value: float, title: str, xlabel: str, fmt: str, color: str
) -> None:
    n_bins = min(40, max(10, len(sim_values) // 40))
    ax.hist(sim_values, bins=n_bins, color=color, edgecolor="white", alpha=0.85)
    ax.axvline(real_value, color=_REAL_COLOR, linestyle="--", linewidth=2)
    rank = float((sim_values < real_value).mean() * 100.0)
    ax.text(
        0.02,
        0.95,
        f"Actual: {fmt.format(real_value)}\n(better than {rank:.0f}% of sims)",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        color=_REAL_COLOR,
        fontweight="bold",
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("How often")


def plot_mc_distributions(
    real: MCRealValues,
    boot: MCResult,
    shuf: MCResult,
    label: str,
    out_dir: Path,
    title_suffix: str = "",
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    title_bit = f" — {title_suffix}" if title_suffix else ""
    fig.suptitle(f"{label} — Monte Carlo distributions{title_bit}", fontsize=14, fontweight="bold")

    _hist_panel(
        axes[0, 0], boot.total_return * 100, real.total_return * 100,
        "Total return (bootstrap)", "Total return (%)", "{:.1f}%", _RETURN_COLOR,
    )

    ax = axes[0, 1]
    n_bins = min(40, max(10, len(boot.max_drawdown) // 40))
    ax.hist(boot.max_drawdown * 100, bins=n_bins, color=_BOOT_COLOR, edgecolor="white", alpha=0.65, label="Bootstrap")
    ax.hist(shuf.max_drawdown * 100, bins=n_bins, color=_SHUFFLE_COLOR, edgecolor="white", alpha=0.65, label="Shuffle")
    ax.axvline(real.max_drawdown * 100, color=_REAL_COLOR, linestyle="--", linewidth=2)
    boot_rank = float((boot.max_drawdown < real.max_drawdown).mean() * 100.0)
    ax.text(
        0.98, 0.95,
        f"Actual: {real.max_drawdown * 100:.1f}%\n(deeper than {100 - boot_rank:.0f}% of bootstrap sims)",
        transform=ax.transAxes, va="top", ha="right", fontsize=8, color=_REAL_COLOR, fontweight="bold",
    )
    ax.set_title("Max drawdown (bootstrap + shuffle)")
    ax.set_xlabel("Max drawdown (%)")
    ax.set_ylabel("How often")
    ax.legend(fontsize=8)

    _hist_panel(
        axes[1, 0], boot.sharpe_ratio, real.sharpe_ratio,
        "Sharpe ratio (bootstrap)", "Sharpe ratio", "{:.2f}", _SHARPE_COLOR,
    )

    finite_pf = boot.profit_factor[np.isfinite(boot.profit_factor)]
    real_pf = real.profit_factor if np.isfinite(real.profit_factor) else float(np.nanmax(finite_pf)) if len(finite_pf) else 0.0
    _hist_panel(
        axes[1, 1], finite_pf, real_pf,
        "Profit factor (bootstrap)", "Profit factor", "{:.2f}", _PF_COLOR,
    )

    plt.tight_layout()
    path = out_dir / f"{_prefix(label, title_suffix)}monte_carlo_distributions.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Monte Carlo distributions saved to {path}")
    return path


def _running_drawdown(equity: np.ndarray) -> np.ndarray:
    running_max = np.maximum.accumulate(equity)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(running_max > 0, (running_max - equity) / running_max, 0.0)


def plot_mc_drawdown_band(
    real: MCRealValues,
    boot: MCResult,
    label: str,
    out_dir: Path,
    title_suffix: str = "",
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    running_max = np.maximum.accumulate(boot.equity_matrix, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd_matrix = np.where(running_max > 0, (running_max - boot.equity_matrix) / running_max, 0.0)
    p5, p50, p95 = np.percentile(dd_matrix, [5, 50, 95], axis=0) * 100
    real_dd = _running_drawdown(real.equity) * 100

    fig, ax = plt.subplots(figsize=(12, 6))
    trade_n = np.arange(dd_matrix.shape[1])
    ax.fill_between(trade_n, p5, p95, color=_BOOT_COLOR, alpha=0.22, label="5th-95th pct (bootstrap)")
    ax.plot(trade_n, p50, color=_BOOT_COLOR, linewidth=1.5, linestyle="--", label="Median simulated")
    ax.plot(np.arange(len(real_dd)), real_dd, color=_REAL_COLOR, linewidth=2.2, label="Actual backtest")
    ax.invert_yaxis()
    title_bit = f" — {title_suffix}" if title_suffix else ""
    ax.set_title(f"{label} — drawdown over time vs simulated range{title_bit}")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Drawdown from peak (%)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    path = out_dir / f"{_prefix(label, title_suffix)}monte_carlo_drawdown_band.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Monte Carlo drawdown band saved to {path}")
    return path


def write_mc_summary_csv(
    real: MCRealValues,
    boot: MCResult,
    shuf: MCResult,
    label: str,
    out_dir: Path,
    title_suffix: str = "",
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for metric, sims, real_val in [
        ("bootstrap_total_return", boot.total_return, real.total_return),
        ("bootstrap_max_drawdown", boot.max_drawdown, real.max_drawdown),
        ("bootstrap_sharpe_ratio", boot.sharpe_ratio, real.sharpe_ratio),
        ("bootstrap_profit_factor", boot.profit_factor[np.isfinite(boot.profit_factor)], real.profit_factor),
        ("shuffle_max_drawdown", shuf.max_drawdown, real.max_drawdown),
    ]:
        if sims is None or len(sims) == 0:
            continue
        row = {"metric": metric, **percentile_summary(sims, real_val)}
        rows.append(row)

    df = pd.DataFrame(rows)
    path = out_dir / f"{_prefix(label, title_suffix)}monte_carlo_summary.csv"
    df.to_csv(path, index=False)
    print(f"Monte Carlo summary CSV saved to {path}")
    return path


def run_monte_carlo_for_phase(
    pnl: np.ndarray,
    initial_capital: float,
    label: str,
    out_dir: Path,
    *,
    n_sims: int = 2000,
    seed: int | None = None,
    title_suffix: str = "",
) -> None:
    """Run both MC methods and generate the full chart + summary set for one phase.

    seed=None (default) gives a fresh random shuffle every run. Passing a seed
    makes the whole run reproducible, including which sample paths the fan
    chart draws (one rng instance is threaded through everything below).
    """
    from core.analysis.monte_carlo import compute_real_values

    rng = np.random.default_rng(seed)
    real = compute_real_values(pnl, initial_capital)
    boot = run_bootstrap(pnl, initial_capital, n_sims, rng)
    shuf = run_shuffle(pnl, initial_capital, n_sims, rng)

    print(
        f"\n--- Monte Carlo ({label}{' — ' + title_suffix if title_suffix else ''}, "
        f"n={len(pnl)} trades, {n_sims} sims{f', seed={seed}' if seed is not None else ''}) ---"
    )
    print(f"  Actual total return : {real.total_return:.1%}")
    print(f"  Actual max drawdown : {real.max_drawdown:.1%}")
    print(f"  Actual Sharpe       : {real.sharpe_ratio:.2f}")
    print(f"  Actual profit factor: {real.profit_factor:.2f}")

    plot_mc_fan(real, boot, shuf, label, out_dir, rng, title_suffix)
    plot_mc_distributions(real, boot, shuf, label, out_dir, title_suffix)
    plot_mc_drawdown_band(real, boot, label, out_dir, title_suffix)
    write_mc_summary_csv(real, boot, shuf, label, out_dir, title_suffix)
