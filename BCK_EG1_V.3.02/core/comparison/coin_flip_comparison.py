"""Is this strategy actually better than a 50/50 coin flip?

Compares a REAL run's output tree against its "coin_flip_baseline" sibling
(see config.json's coin_flip_baseline block and core/strategy/coin_flip.cpp
on the C++ side -- that's what produces the *_coin_flip tree this module
reads; it never touches signals or re-runs the engine itself). Both trees
must already exist on disk: run the same CLI once with
coin_flip_baseline.enabled=false, once with it true, THEN run this.

Three comparisons, one per run mode:
  - compare_standard()     -- standard/<LABEL> vs standard_coin_flip/<LABEL>
  - compare_rolling()      -- rolling_validation/<LABEL> vs
                               rolling_validation_coin_flip/<LABEL> (walk-forward
                               out-of-sample combined CSV, the fairest number
                               this engine produces -- same file
                               core/comparison/strategy_comparison.py reads)
  - compare_monte_carlo()  -- reuses core/analysis/monte_carlo.py's existing
                               bootstrap (fast -- resamples an already-computed
                               trades.csv, doesn't re-run the C++ engine, which
                               is tick-loading-bound and would be slow to
                               re-run hundreds of times) on BOTH trees'
                               out-of-sample trades, and reports what
                               percentile the real run's own Sharpe/return
                               fall at within the coin-flip run's bootstrap
                               distribution -- a concrete "beat N% of random"
                               number, not just a picture.

Chart/color conventions, _finite_bar (inf-safe bar plotting -- profit_factor
can be +inf when a subset has zero losing trades, confirmed 2026-09 to
otherwise corrupt matplotlib's rendering of sibling subplots) and
_chained_equity (rolling-validation's per-window capital resets need
chaining, not a raw cumulative read) are copied from
core/comparison/strategy_comparison.py rather than imported, to keep that
module's cross-STRATEGY scope separate from this real-vs-random scope --
they're small and this avoids a real-strategy-comparison module depending on
a coin-flip-specific one or vice versa.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.config.config_loader import (get_strategy_output_root, get_monte_carlo_n_sims, get_monte_carlo_seed,
                                       get_trading_params)
from core.reporting import mpl_setup  # noqa: F401 -- Agg backend before pyplot
import core.reporting.winlong  # noqa: F401 -- long-path-safe savefig/to_csv
import matplotlib.pyplot as plt

_REAL_COLOR = "#2980b9"
_COIN_FLIP_COLOR = "#7f8c8d"


def _strategy_root() -> Path:
    return get_strategy_output_root()


def discover_labels() -> dict[str, list[str]]:
    """Every label (symbol, MULTI_BACKTEST, MULTI_ROLLING_VALIDATION) that
    has BOTH a real and a coin-flip tree already on disk for the active
    strategy, split by mode -- {"standard": [...], "rolling": [...]}. Used
    by scripts/06_coin_flip_comparison.py to build an interactive menu instead of
    requiring the label to be typed by hand."""
    root = _strategy_root()
    found: dict[str, list[str]] = {"standard": [], "rolling": []}

    standard_dir = root / "standard"
    standard_cf_dir = root / "standard_coin_flip"
    if standard_dir.is_dir() and standard_cf_dir.is_dir():
        real_labels = {p.name for p in standard_dir.iterdir() if p.is_dir()}
        cf_labels = {p.name for p in standard_cf_dir.iterdir() if p.is_dir()}
        found["standard"] = sorted(real_labels & cf_labels)

    rolling_dir = root / "rolling_validation"
    rolling_cf_dir = root / "rolling_validation_coin_flip"
    if rolling_dir.is_dir() and rolling_cf_dir.is_dir():
        real_labels = {p.name for p in rolling_dir.iterdir() if p.is_dir()}
        cf_labels = {p.name for p in rolling_cf_dir.iterdir() if p.is_dir()}
        found["rolling"] = sorted(real_labels & cf_labels)

    return found


def _finite_bar(values: list[float], fmt: str) -> tuple[list[float], list[str]]:
    """See core/reporting/trade_analysis.py's identical helper for the full
    story: profit_factor can be +inf (zero losing trades in a subset), and
    handing that straight to ax.bar() doesn't just look odd in its own panel
    -- it silently corrupts matplotlib's Agg rendering of OTHER subplots in
    the same figure too. Cap it to a visible finite height and label it."""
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
    """See core/comparison/strategy_comparison.py's identical helper for the
    full story: capital_after resets at rolling-validation window boundaries,
    so a raw plot of it is a misleading sawtooth. Chains each trade's own
    fractional return instead, starting from the configured account size (so
    the y axis reads actual account dollars; for a standard run this is identical
    to capital_after itself)."""
    if start_capital is None:
        start_capital = _account_size()
    capital_before = trades["capital_after"] - trades["pnl"]
    trade_return = trades["pnl"] / capital_before
    return start_capital * (1.0 + trade_return).cumprod()


def _fmt_pct(x: float) -> str:
    return f"{x:.1%}" if np.isfinite(x) else ("inf" if x > 0 else "-inf" if x < 0 else "n/a")


def _metrics_from_trades(trades: pd.DataFrame, initial_capital: float) -> dict:
    from core.metrics.metrics import compute_all_metrics, win_rate as calc_win_rate

    metrics = compute_all_metrics(trades, initial_capital)
    # win_rate isn't part of compute_all_metrics()'s return (see
    # core/metrics/rolling_metrics.py's metrics_from_trades(), which computes
    # it the same way, separately) -- merge it in so callers here can rely on
    # every metrics dict having it, rather than silently defaulting to 0.0.
    metrics["win_rate"] = calc_win_rate(trades["pnl"].to_numpy(dtype=np.float64))
    return metrics


def _plot_equity_overlay(real_trades: pd.DataFrame, coin_flip_trades: pd.DataFrame, title: str, out_path: Path,
                          date_col: str = "date") -> Path:
    plt.figure(figsize=(13, 6.5))
    for name, trades, color in (("Real strategy", real_trades, _REAL_COLOR),
                                 ("Coin-flip baseline", coin_flip_trades, _COIN_FLIP_COLOR)):
        equity = _chained_equity(trades)
        plt.plot(pd.to_datetime(trades[date_col]), equity, linewidth=2, label=name, color=color)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(f"Account Equity (USD) -- starting ${_account_size():,.0f}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def _plot_metric_bars(real_metrics: dict, coin_flip_metrics: dict, title: str, out_path: Path) -> Path:
    panels = [
        ("profit_factor", "Profit Factor", "{:.2f}"),
        ("sharpe_ratio", "Sharpe Ratio", "{:.2f}"),
        ("sortino_ratio", "Sortino Ratio", "{:.2f}"),
        ("total_return", "Total Return", "{:.1%}"),
        ("win_rate", "Win Rate", "{:.1%}"),
        ("max_drawdown_pct", "Max Drawdown", "{:.1%}"),
    ]
    names = ["Real strategy", "Coin-flip baseline"]
    colors = [_REAL_COLOR, _COIN_FLIP_COLOR]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, (col, panel_title, fmt) in zip(axes.flat, panels):
        raw = [real_metrics.get(col, 0.0), coin_flip_metrics.get(col, 0.0)]
        values, labels = _finite_bar(raw, fmt)
        bars = ax.bar(names, values, color=colors, edgecolor="white")
        ax.set_title(panel_title, fontsize=10)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.grid(alpha=0.3, axis="y")
        for bar, label in zip(bars, labels):
            ax.annotate(label, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom" if bar.get_height() >= 0 else "top", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _summary_lines(real_metrics: dict, coin_flip_metrics: dict, real_n: int, coin_flip_n: int) -> list[str]:
    lines = [
        f"Real strategy: {real_n} trades | profit factor {real_metrics.get('profit_factor', float('nan')):.2f} | "
        f"Sharpe {real_metrics.get('sharpe_ratio', float('nan')):.2f} | "
        f"total return {_fmt_pct(real_metrics.get('total_return', 0.0))} | "
        f"win rate {_fmt_pct(real_metrics.get('win_rate', 0.0))}",
        f"Coin flip:     {coin_flip_n} trades | profit factor {coin_flip_metrics.get('profit_factor', float('nan')):.2f} | "
        f"Sharpe {coin_flip_metrics.get('sharpe_ratio', float('nan')):.2f} | "
        f"total return {_fmt_pct(coin_flip_metrics.get('total_return', 0.0))} | "
        f"win rate {_fmt_pct(coin_flip_metrics.get('win_rate', 0.0))}",
    ]
    real_sharpe = real_metrics.get("sharpe_ratio", 0.0)
    coin_sharpe = coin_flip_metrics.get("sharpe_ratio", 0.0)
    verdict = "beats" if real_sharpe > coin_sharpe else ("ties" if real_sharpe == coin_sharpe else "UNDERPERFORMS")
    lines.append(f"-> Real strategy's Sharpe {verdict} this seed's coin-flip baseline "
                 f"({real_sharpe:.2f} vs {coin_sharpe:.2f}).")
    return lines


def _rolling_oos_csv(root: Path, mode_dir_name: str, label: str) -> Path:
    """Combined walk-forward out-of-sample trades. The C++ engine writes this as all_windows.csv; older
    layouts used trades_out_of_sample.csv, so accept either."""
    csv_dir = root / mode_dir_name / label / "02_walk_forward" / "combined" / "out_of_sample" / "csv"
    for name in ("trades_out_of_sample.csv", "all_windows.csv"):
        if (csv_dir / name).exists():
            return csv_dir / name
    return csv_dir / "trades_out_of_sample.csv"  # let _read_trades raise a clear error


def _read_trades(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run the same CLI once with config.json's coin_flip_baseline.enabled "
            f"matching whichever tree is missing, then retry."
        )
    return pd.read_csv(csv_path, parse_dates=["date"])


def _initial_capital(trades: pd.DataFrame) -> float:
    return float(trades["capital_after"].iloc[0] - trades["pnl"].iloc[0])


def compare_standard(label: str, out_dir: Path | None = None) -> dict[str, Path]:
    """label: a symbol (e.g. "XAUUSD") for a single-symbol run, or
    "MULTI_BACKTEST" for a portfolio run. Reads whichever phase actually has
    an out-of-sample CSV (falls back to backtest/in_sample if walk-forward
    is disabled)."""
    root = _strategy_root()
    real_dir = root / "standard" / label
    coin_flip_dir = root / "standard_coin_flip" / label

    def _phase_csv(base: Path) -> Path:
        oos = base / "out_of_sample" / "trades_out_of_sample.csv"
        if oos.exists():
            return oos
        for name in ("in_sample", "backtest"):
            p = base / name / "trades.csv"
            if p.exists():
                return p
        return oos  # let _read_trades raise a clear error

    real_trades = _read_trades(_phase_csv(real_dir))
    coin_flip_trades = _read_trades(_phase_csv(coin_flip_dir))
    real_metrics = _metrics_from_trades(real_trades, _initial_capital(real_trades))
    coin_flip_metrics = _metrics_from_trades(coin_flip_trades, _initial_capital(coin_flip_trades))

    out_dir = out_dir or (root / "coin_flip_comparison" / "standard" / label)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "equity": _plot_equity_overlay(real_trades, coin_flip_trades, f"{label} -- Real vs Coin-Flip (Standard)",
                                        out_dir / "equity_overlay.png"),
        "metrics": _plot_metric_bars(real_metrics, coin_flip_metrics, f"{label} -- Real vs Coin-Flip (Standard)",
                                      out_dir / "metric_comparison.png"),
    }
    summary = _summary_lines(real_metrics, coin_flip_metrics, len(real_trades), len(coin_flip_trades))
    (out_dir / "summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print(f"\n--- Coin-flip comparison (standard, {label}) ---")
    for line in summary:
        print(f"  {line}")
    for name, path in paths.items():
        print(f"  Chart saved ({name}): {path}")
    return paths


def compare_rolling(label: str, out_dir: Path | None = None) -> dict[str, Path]:
    """label: a symbol, or "MULTI_ROLLING_VALIDATION" for a portfolio run.
    Compares the walk-forward out-of-sample combined CSV -- the same file
    core/comparison/strategy_comparison.py treats as "the fairest number this
    engine produces"."""
    root = _strategy_root()

    def _oos_csv(mode_dir_name: str) -> Path:
        return _rolling_oos_csv(root, mode_dir_name, label)

    real_trades = _read_trades(_oos_csv("rolling_validation"))
    coin_flip_trades = _read_trades(_oos_csv("rolling_validation_coin_flip"))
    real_metrics = _metrics_from_trades(real_trades, _initial_capital(real_trades))
    coin_flip_metrics = _metrics_from_trades(coin_flip_trades, _initial_capital(coin_flip_trades))

    out_dir = out_dir or (root / "coin_flip_comparison" / "rolling_validation" / label)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "equity": _plot_equity_overlay(real_trades, coin_flip_trades,
                                        f"{label} -- Real vs Coin-Flip (Rolling Validation, Out-of-Sample)",
                                        out_dir / "equity_overlay.png"),
        "metrics": _plot_metric_bars(real_metrics, coin_flip_metrics,
                                      f"{label} -- Real vs Coin-Flip (Rolling Validation, Out-of-Sample)",
                                      out_dir / "metric_comparison.png"),
    }
    summary = _summary_lines(real_metrics, coin_flip_metrics, len(real_trades), len(coin_flip_trades))
    (out_dir / "summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print(f"\n--- Coin-flip comparison (rolling validation, {label}) ---")
    for line in summary:
        print(f"  {line}")
    for name, path in paths.items():
        print(f"  Chart saved ({name}): {path}")
    return paths


def compare_monte_carlo(label: str, mode: str = "standard", out_dir: Path | None = None) -> dict[str, Path]:
    """mode: "standard" or "rolling". Bootstraps BOTH trees' out-of-sample
    trades (core/analysis/monte_carlo.py's existing, fast resampler -- no
    C++ engine re-run) and reports the percentile the real run's own point
    estimate falls at within the coin-flip run's bootstrap distribution."""
    from core.analysis.monte_carlo import compute_real_values, run_bootstrap, percentile_rank

    root = _strategy_root()
    if mode == "standard":
        def _csv(mode_dir_name: str) -> Path:
            base = root / mode_dir_name / label
            oos = base / "out_of_sample" / "trades_out_of_sample.csv"
            if oos.exists():
                return oos
            for name in ("in_sample", "backtest"):
                p = base / name / "trades.csv"
                if p.exists():
                    return p
            return oos
        real_csv, coin_flip_csv = _csv("standard"), _csv("standard_coin_flip")
    elif mode == "rolling":
        def _csv(mode_dir_name: str) -> Path:
            return _rolling_oos_csv(root, mode_dir_name, label)
        real_csv, coin_flip_csv = _csv("rolling_validation"), _csv("rolling_validation_coin_flip")
    else:
        raise ValueError(f"mode must be 'standard' or 'rolling', got {mode!r}")

    real_trades, coin_flip_trades = _read_trades(real_csv), _read_trades(coin_flip_csv)
    real_pnl = real_trades["pnl"].to_numpy(dtype=np.float64)
    coin_flip_pnl = coin_flip_trades["pnl"].to_numpy(dtype=np.float64)
    real_ic = _initial_capital(real_trades)
    coin_flip_ic = _initial_capital(coin_flip_trades)

    n_sims = get_monte_carlo_n_sims()
    seed = get_monte_carlo_seed()
    rng = np.random.default_rng(seed)

    real_values = compute_real_values(real_pnl, real_ic)
    real_boot = run_bootstrap(real_pnl, real_ic, n_sims, rng)
    coin_flip_boot = run_bootstrap(coin_flip_pnl, coin_flip_ic, n_sims, rng)

    sharpe_percentile = percentile_rank(real_values.sharpe_ratio, coin_flip_boot.sharpe_ratio)
    return_percentile = percentile_rank(real_values.total_return, coin_flip_boot.total_return)

    out_dir = out_dir or (root / "coin_flip_comparison" / f"monte_carlo_{mode}" / label)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax_sharpe, ax_return) = plt.subplots(1, 2, figsize=(15, 6))
    for ax, real_dist, coin_dist, real_point, title, fmt in (
        (ax_sharpe, real_boot.sharpe_ratio, coin_flip_boot.sharpe_ratio, real_values.sharpe_ratio,
         "Sharpe Ratio -- Bootstrap Distribution", "{:.2f}"),
        (ax_return, real_boot.total_return, coin_flip_boot.total_return, real_values.total_return,
         "Total Return -- Bootstrap Distribution", "{:.1%}"),
    ):
        # profit_factor-style +inf can appear in a bootstrap draw with zero
        # sampled losses -- filter before histogramming (see _finite_bar's
        # docstring for why an inf value can't just be plotted as-is).
        real_finite = real_dist[np.isfinite(real_dist)]
        coin_finite = coin_dist[np.isfinite(coin_dist)]
        ax.hist(coin_finite, bins=60, color=_COIN_FLIP_COLOR, alpha=0.55, label="Coin-flip (bootstrap)", density=True)
        ax.hist(real_finite, bins=60, color=_REAL_COLOR, alpha=0.55, label="Real strategy (bootstrap)", density=True)
        ax.axvline(real_point, color=_REAL_COLOR, linewidth=2.5, linestyle="--",
                    label=f"Real strategy's actual result ({fmt.format(real_point)})")
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(f"{label} -- Real vs Coin-Flip Monte Carlo ({mode})", fontsize=14, fontweight="bold")
    plt.tight_layout()
    dist_path = out_dir / "monte_carlo_overlay.png"
    fig.savefig(dist_path, dpi=150)
    plt.close(fig)

    summary = [
        f"Real strategy's actual Sharpe ({real_values.sharpe_ratio:.2f}) beat {sharpe_percentile:.1f}% of the "
        f"coin-flip baseline's own {n_sims} bootstrap simulations.",
        f"Real strategy's actual total return ({_fmt_pct(real_values.total_return)}) beat {return_percentile:.1f}% "
        f"of the coin-flip baseline's own {n_sims} bootstrap simulations.",
    ]
    (out_dir / "summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print(f"\n--- Coin-flip Monte Carlo comparison ({mode}, {label}) ---")
    for line in summary:
        print(f"  {line}")
    print(f"  Chart saved: {dist_path}")
    return {"monte_carlo_overlay": dist_path}
