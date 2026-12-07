"""Equity-aware FTMO risk: what the whole PORTFOLIO's equity -- closed profit AND open (floating) profit of every position
held at the same time -- does inside each trading day, measured against FTMO's loss limits.

Why this exists. FTMO measures its daily-loss and loss limits on EQUITY (balance + floating P&L), not on closed trades.
The FTMO simulator (ftmo_simulator.py) works from each day's running sum of CLOSED trades, so it cannot see (a) a position
that was deep underwater before it closed, (b) several symbols' floating losses adding up at the same moment, or (c) how
much profit the account was showing before it gave it back. This module reconstructs the intraday portfolio equity and
reports exactly those things; it never changes the simulator or its results.

How the equity is rebuilt (post-hoc, from files the engine already writes -- no re-simulation):
  - every trade carries actual_entry_time / actual_exit_time, its net pnl, and open_pnl_path: its open profit at 21 evenly
    spaced moments from entry to exit (marked to bid/ask ticks, gross of commission);
  - equity(t) = realised net pnl of trades closed by t + the (linearly interpolated) open profit of trades open at t.
  It is an APPROXIMATION at 21 points per trade: a spike between two saved points is invisible, so real tick-level dips can
  be somewhat deeper than reported here -- read every dip as "at least this deep". The exact version would need the engine to
  record portfolio equity itself.

Days are calendar days of the timestamps as stored (the tick data's clock); FTMO resets at midnight CE(S)T, so a strategy
trading across that boundary would be split slightly differently -- `day_offset_hours` shifts the boundary if needed.

What is reported per run (see run_equity_risk):
  daily table      per day: start balance, peak and worst equity vs the start-of-day balance (what the daily-loss limit is
                   measured against), close, realised result, whether the peak came before the worst (a round trip)
  limit usage      how much of the daily allowance (5% two-step / 3% one-step of the INITIAL balance) the worst point used,
                   closed-trade basis vs live-equity basis; the static 10% total limit; the fall below the highest balance
  round trips      days that showed +x% and closed at or below zero; best day's share of total profit
  episodes         the account's biggest "made it, then lost it" stretches: profit at the high, depth, time to bottom
  Monte Carlo      Stage 1 pass rate and funded rate with day-worst taken from closed trades vs from live equity, same seed
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from core.analysis.ftmo_rules import FtmoConfig
from core.analysis.ftmo_simulator import DayBlocks, simulate_funnel
from core.reporting import mpl_setup  # noqa: F401  (sets Agg + fast PNG before pyplot)
import matplotlib.pyplot as plt
from core.reporting.money_format import abbrev_money

REQUIRED_COLUMNS = ("actual_entry_time", "actual_exit_time", "pnl", "open_pnl_path")
ROUND_TRIP_THRESHOLDS_PCT = (1.0, 2.0, 3.0, 5.0)
ONE_STEP_DAILY_PCT = 3.0  # FTMO 1-Step Challenge; the 2-Step limit comes from the config (stage1.max_daily_loss_pct)
_GREEN, _RED, _BLUE, _GREY, _DARK = "#27ae60", "#c0392b", "#2980b9", "#95a5a6", "#2c3e50"


def has_equity_data(df: pd.DataFrame | None) -> bool:
    return df is not None and not df.empty and all(c in df.columns for c in REQUIRED_COLUMNS)


# --------------------------------------------------------------------------- the equity timeline
@dataclass
class Timeline:
    t: np.ndarray        # seconds, sorted, unique
    equity: np.ndarray   # cumulative profit incl. open positions, vs the starting balance
    balance: np.ndarray  # cumulative CLOSED profit (net of costs) at each moment
    n_open: np.ndarray   # positions open at each moment


def _seconds(col: pd.Series) -> np.ndarray:
    return pd.to_datetime(col, format="ISO8601").astype("datetime64[ns]").astype("int64").to_numpy() / 1e9


def equity_timeline(trades: pd.DataFrame) -> Timeline | None:
    """The portfolio's equity at every moment any trade has a saved open-profit point or closes. Rows with an unusable
    time or path are skipped. None if nothing is usable."""
    t0s, t1s, pnls, paths = [], [], [], []
    a, b = _seconds(trades["actual_entry_time"]), _seconds(trades["actual_exit_time"])
    for t0, t1, pnl, raw in zip(a, b, trades["pnl"].to_numpy(float), trades["open_pnl_path"].astype(str)):
        try:
            p = np.array([float(x) for x in raw.split("|")], dtype=float)
        except ValueError:
            continue
        if len(p) < 2 or not np.isfinite(t0) or not np.isfinite(t1) or t1 < t0:
            continue
        t0s.append(t0), t1s.append(t1), pnls.append(pnl), paths.append(p)
    if not paths:
        return None
    grid = np.unique(np.concatenate([np.linspace(s, e, len(p)) for s, e, p in zip(t0s, t1s, paths)] + [np.array(t1s)]))
    delta = np.zeros(len(grid))
    np.add.at(delta, np.searchsorted(grid, t1s, side="left"), pnls)
    balance = np.cumsum(delta)
    floating = np.zeros(len(grid))
    n_open = np.zeros(len(grid), dtype=int)
    for s, e, p in zip(t0s, t1s, paths):
        lo, hi = np.searchsorted(grid, s, side="left"), np.searchsorted(grid, e, side="left")  # open while s <= t < e
        if hi > lo:
            floating[lo:hi] += np.interp(grid[lo:hi], np.linspace(s, e, len(p)), p)
            n_open[lo:hi] += 1
    return Timeline(grid, balance + floating, balance, n_open)


# --------------------------------------------------------------------------- per-day table
def _days(tl: Timeline, day_offset_hours: float) -> list[dict]:
    day = np.floor((tl.t + day_offset_hours * 3600.0) / 86400.0).astype(np.int64)
    cuts = np.flatnonzero(np.diff(day)) + 1
    starts, ends = np.concatenate(([0], cuts)), np.concatenate((cuts, [len(day)]))
    rows, prev_equity, prev_balance = [], 0.0, 0.0  # the account starts flat at the starting balance
    for s, e in zip(starts, ends):
        eq, bal = tl.equity[s:e], tl.balance[s:e]
        opening = np.concatenate(([prev_equity], eq))  # a day opens with whatever floating P&L was carried in
        rel = opening - prev_balance
        peak_i, worst_i = int(rel.argmax()), int(rel.argmin())
        rows.append({
            "date": pd.Timestamp(int(day[s]) * 86400, unit="s").normalize(),
            "start_balance_usd": prev_balance,
            "peak_usd": float(rel.max()),
            "worst_usd": float(rel.min()),
            "close_usd": float(eq[-1] - prev_balance),
            "realized_usd": float(bal[-1] - prev_balance),
            "closed_worst_usd": float(min(0.0, (bal - prev_balance).min())),  # the closed-trade view the simulator uses
            "peak_before_worst": peak_i < worst_i,
            "max_open": int(tl.n_open[s:e].max()),
        })
        prev_equity, prev_balance = float(eq[-1]), float(bal[-1])
    return rows


def daily_equity_table(trades: pd.DataFrame, window_id_col: str | None = None, day_offset_hours: float = 0.0) -> pd.DataFrame:
    """One row per active day (per window, when the trades are stitched rolling-validation windows -- overlapping windows
    are independent histories and must never be summed into one equity curve). All dollar columns are relative to
    the balance at the start of that day, except start_balance_usd (cumulative closed profit so far in that window)."""
    groups = [(None, trades)] if not (window_id_col and window_id_col in trades.columns) else list(trades.groupby(window_id_col, sort=True))
    parts = []
    for wid, g in groups:
        tl = equity_timeline(g)
        if tl is None:
            continue
        d = pd.DataFrame(_days(tl, day_offset_hours))
        if wid is not None:
            d.insert(0, "window_id", wid)
        parts.append(d)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    key = ["window_id", "date"] if "window_id" in out.columns else ["date"]
    return out.sort_values(key, kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- "made it, then lost it" episodes
def profit_reversal_episodes(trades: pd.DataFrame, initial_capital: float, window_id_col: str | None = None, top_n: int = 8) -> pd.DataFrame:
    """The account's biggest drops from a running equity high (live equity, so floating P&L counts): the profit it had
    made at the high, how deep it fell, and how long that took. Windows are independent histories."""
    windowed = bool(window_id_col and window_id_col in trades.columns)
    groups = list(trades.groupby(window_id_col, sort=True)) if windowed else [(None, trades)]
    rows: list[dict] = []
    for wid, g in groups:
        tl = equity_timeline(g)
        if tl is None:
            continue
        eq = np.concatenate(([0.0], tl.equity))
        t = np.concatenate(([tl.t[0]], tl.t))

        def emit(p: int, tr: int, recovered: bool) -> None:
            rows.append({
                **({"window_id": wid} if windowed else {}),
                "peak_time": pd.Timestamp(t[p], unit="s"), "trough_time": pd.Timestamp(t[tr], unit="s"),
                "profit_at_peak_usd": float(eq[p]), "trough_equity_usd": float(eq[tr]), "depth_usd": float(eq[p] - eq[tr]),
                "depth_pct_of_initial": float((eq[p] - eq[tr]) / initial_capital * 100.0),
                "profit_at_peak_pct_of_initial": float(eq[p] / initial_capital * 100.0),
                "hours_peak_to_trough": float((t[tr] - t[p]) / 3600.0), "recovered": recovered,
            })

        peak_i = trough_i = 0
        for i in range(1, len(eq)):
            if eq[i] >= eq[peak_i]:  # a new high (or back to it): the stretch since the last high is over
                if eq[trough_i] < eq[peak_i]:
                    emit(peak_i, trough_i, True)
                peak_i = trough_i = i
            elif eq[i] < eq[trough_i]:
                trough_i = i
        if eq[trough_i] < eq[peak_i]:
            emit(peak_i, trough_i, False)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("depth_usd", ascending=False).head(top_n).reset_index(drop=True)


# --------------------------------------------------------------------------- rule checks
def risk_summary(daily: pd.DataFrame, trades: pd.DataFrame, initial_capital: float, cfg: FtmoConfig,
                 window_id_col: str | None = None) -> dict:
    """Closest approach to every limit, closed basis vs live-equity basis, plus round-trip counts."""
    out: dict = {"days": int(len(daily)), "initial_capital": float(initial_capital)}
    for name, pct in (("two_step", cfg.stage1.max_daily_loss_pct), ("one_step", ONE_STEP_DAILY_PCT)):
        allowance = pct / 100.0 * initial_capital
        for basis, col in (("closed", "closed_worst_usd"), ("equity", "worst_usd")):
            used = np.maximum(0.0, -daily[col].to_numpy()) / allowance
            out[f"daily_{name}_{basis}_max_used_pct"] = float(used.max() * 100.0)
            out[f"daily_{name}_{basis}_days_over_50pct"] = int((used > 0.5).sum())
            out[f"daily_{name}_{basis}_days_over_80pct"] = int((used > 0.8).sum())
            out[f"daily_{name}_{basis}_breach_days"] = int((used >= 1.0).sum())
        out[f"daily_{name}_allowance_usd"] = float(allowance)

    # total loss: the static floor (stage rules) and the fall below the highest balance (the 1-Step's trailing limit)
    groups = [(None, trades)] if not (window_id_col and window_id_col in trades.columns) else list(trades.groupby(window_id_col, sort=True))
    lowest, trail = 0.0, 0.0
    for _, g in groups:
        tl = equity_timeline(g)
        if tl is None:
            continue
        lowest = min(lowest, float(tl.equity.min()))
        trail = max(trail, float((np.maximum.accumulate(np.maximum(tl.balance, 0.0)) - tl.equity).max()))
    out["lowest_equity_pct_of_initial"] = lowest / initial_capital * 100.0
    out["static_total_limit_pct"] = cfg.stage1.max_total_loss_pct
    out["max_fall_below_highest_balance_pct"] = trail / initial_capital * 100.0

    peak, close = daily["peak_usd"].to_numpy(), daily["close_usd"].to_numpy()
    for thr in ROUND_TRIP_THRESHOLDS_PCT:
        reached = peak >= thr / 100.0 * initial_capital
        out[f"days_peak_ge_{thr:g}pct"] = int(reached.sum())
        out[f"days_peak_ge_{thr:g}pct_closed_at_or_below_zero"] = int((reached & (close <= 0)).sum())
    realized = daily["realized_usd"].to_numpy()
    total = realized.sum()
    out["total_profit_usd"] = float(total)
    out["best_day_usd"] = float(realized.max()) if len(realized) else 0.0
    out["best_day_share_of_total_profit_pct"] = float(realized.max() / total * 100.0) if total > 0 else float("nan")
    pos = realized[realized > 0].sum()
    out["best_day_share_of_positive_days_pct"] = float(realized.max() / pos * 100.0) if pos > 0 else float("nan")
    out["max_positions_open_at_once"] = int(daily["max_open"].max()) if len(daily) else 0
    return out


# --------------------------------------------------------------------------- Monte Carlo: closed basis vs equity basis
def day_blocks_from_daily(daily: pd.DataFrame, initial_capital: float, equity_basis: bool) -> DayBlocks:
    """DayBlocks (see ftmo_simulator.py) from this module's day table. equity_basis=False takes each day's worst point from
    the closed-trade running sum (the simulator's usual view of a day), True from live equity -- identical days and results
    otherwise, so any difference in the simulated outcome is the equity effect alone."""
    net = daily["realized_usd"].to_numpy(float) / initial_capital
    worst = daily["worst_usd" if equity_basis else "closed_worst_usd"].to_numpy(float) / initial_capital
    worst = np.minimum(worst, np.minimum(net, 0.0))  # the simulator's invariant: worst <= 0 and worst <= close
    dates = pd.to_datetime(daily["date"])
    gap = np.ones(len(daily), dtype=np.int64)
    diffs = dates.diff().dt.days.to_numpy()
    same = np.ones(len(daily), dtype=bool)
    if "window_id" in daily.columns:
        w = daily["window_id"].to_numpy()
        same[1:] = w[1:] == w[:-1]
    same[0] = False
    gap[same] = np.nan_to_num(diffs[same], nan=1).astype(np.int64)
    return DayBlocks(day_net=net, day_worst=worst, day_gap=gap, n_days=len(daily), n_trades=0)


def monte_carlo_comparison(daily: pd.DataFrame, initial_capital: float, cfg: FtmoConfig) -> dict:
    out = {}
    for basis, flag in (("closed", False), ("equity", True)):
        blocks = day_blocks_from_daily(daily, initial_capital, flag)
        f = simulate_funnel(blocks, np.random.default_rng(cfg.seed), cfg.n_sims, cfg)
        out[f"stage1_pass_rate_{basis}"] = float(f.ever_reached_stage2.mean())
        out[f"funded_rate_{basis}"] = float(f.funded.mean())
    return out


# --------------------------------------------------------------------------- chart
def _esc(text: str) -> str:
    return text.replace("$", "\\$")


def _usd(v: float) -> str:
    """Plain text like $12.50K or -$3.00K -- escape it (once) with _esc() before drawing it."""
    return ("-" if v < 0 else "") + abbrev_money(abs(v))


def plot_equity_risk(daily: pd.DataFrame, episodes: pd.DataFrame, summary: dict, mc: dict, cfg: FtmoConfig,
                     label: str, out_dir: Path, prefix: str, title_bit: str) -> Path:
    initial = summary["initial_capital"]
    pct = lambda s: s / initial * 100.0  # noqa: E731
    fig, axes = plt.subplots(2, 3, figsize=(21, 12))
    fig.suptitle(_esc(f"{label} — portfolio equity vs FTMO limits{title_bit}\n"
                      f"{summary['days']} trading days, approximate live equity (closed + open positions), account {_usd(initial)}"),
                 fontsize=14, fontweight="bold")
    two, one = cfg.stage1.max_daily_loss_pct, ONE_STEP_DAILY_PCT

    # (0,0) every day: how high it went, how low, where it closed -- against the daily limits
    ax = axes[0, 0]
    x = np.arange(len(daily))
    ax.bar(x, pct(daily["peak_usd"]), color=_GREEN, width=1.0, label="best point of the day")
    ax.bar(x, pct(daily["worst_usd"]), color=_RED, width=1.0, label="worst point of the day")
    ax.scatter(x, pct(daily["close_usd"]), s=5, color=_DARK, zorder=3, label="where the day closed")
    ax.axhline(-two, color=_RED, linestyle="--", linewidth=1.3, label=f"daily limit {two:g}% (2-Step)")
    ax.axhline(-one, color="#e67e22", linestyle=":", linewidth=1.3, label=f"daily limit {one:g}% (1-Step)")
    ax.set_xlabel("Trading day (oldest first)")
    ax.set_ylabel("% of initial account, vs the day's starting balance")
    ax.set_title("Each day's best and worst equity")
    ax.legend(fontsize=7, loc="upper left")

    # (0,1) the worst days, closed-trade view vs live equity
    ax = axes[0, 1]
    top = daily.assign(allow=lambda d: np.maximum(0.0, -d["worst_usd"]) / (two / 100.0 * initial)).nlargest(10, "allow").iloc[::-1]
    y = np.arange(len(top))
    ax.barh(y + 0.2, np.maximum(0.0, -top["closed_worst_usd"]) / (two / 100.0 * initial) * 100, 0.4, color=_GREY, label="closed trades only")
    ax.barh(y - 0.2, top["allow"] * 100, 0.4, color=_RED, label="live equity (open trades counted)")
    ax.axvline(100, color=_RED, linestyle="--", linewidth=1.3)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{d:%Y-%m-%d}" for d in top["date"]], fontsize=8)
    ax.set_xlabel(f"% of the {two:g}% daily allowance used (100% = breach)")
    ax.set_title("The 10 days closest to the daily limit")
    ax.legend(fontsize=8)

    # (0,2) round trips: day peak vs day close
    ax = axes[0, 2]
    pk, cl = pct(daily["peak_usd"]), pct(daily["close_usd"])
    lost = (cl <= 0) & (pk >= ROUND_TRIP_THRESHOLDS_PCT[0])
    ax.scatter(pk[~lost], cl[~lost], s=14, color=_BLUE, alpha=0.6, label="closed above zero")
    ax.scatter(pk[lost], cl[lost], s=22, color=_RED, label=f"+{ROUND_TRIP_THRESHOLDS_PCT[0]:g}% or more at the best point, closed at/below zero")
    lim = max(float(np.nanmax(pk)) if len(pk) else 1.0, 0.5)
    ax.plot([0, lim], [0, lim], color=_GREY, linestyle=":", linewidth=1)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Best equity point of the day (% of initial account)")
    ax.set_ylabel("Where the day closed (%)")
    ax.set_title("Made it, then lost it: peak vs close")
    ax.legend(fontsize=7, loc="upper left")

    # (1,0) biggest profit -> reversal stretches over the whole run
    ax = axes[1, 0]
    if len(episodes):
        e = episodes.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(e))
        ax.barh(y, e["profit_at_peak_usd"], color=_BLUE, label="profit made at the high")
        ax.barh(y, -e["depth_usd"], left=e["profit_at_peak_usd"], color=_RED, label="then lost")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{t:%Y-%m-%d}" for t in e["peak_time"]], fontsize=8)
        for yi, (p, d) in enumerate(zip(e["profit_at_peak_usd"], e["depth_usd"])):
            ax.text(max(p, 0), yi, _esc(f"  lost {_usd(d)} ({d / initial * 100:.1f}% of account)"), va="center", fontsize=7)
        ax.set_xlabel("Account profit (USD) at the high, and how much of it was then lost")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    else:
        ax.text(0.5, 0.5, "no reversals", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Biggest profit-then-reversal stretches (live equity)")
    if len(episodes):
        ax.set_xlim(right=ax.get_xlim()[1] * 1.45)  # room for the "lost ..." labels

    # (1,1) live equity through time with its running high
    ax = axes[1, 1]
    eod = np.cumsum(daily["realized_usd"].to_numpy())
    ax.plot(x, eod, color=_DARK, linewidth=1.2, label="closed profit, end of day")
    ax.plot(x, np.maximum.accumulate(eod), color=_GREEN, linewidth=1, linestyle="--", label="running high")
    ax.fill_between(x, eod + daily["worst_usd"].to_numpy(), eod, color=_RED, alpha=0.25, label="worst point inside the day")
    ax.axhline(-cfg.stage1.max_total_loss_pct / 100.0 * initial, color=_RED, linestyle="--", linewidth=1.2, label="total loss limit")
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Profit vs starting balance (USD)")
    ax.set_title("Equity through time")
    ax.legend(fontsize=7)

    # (1,2) the numbers
    ax = axes[1, 2]
    ax.axis("off")
    s = summary
    L = [
        "Closest approach to the limits (worst point / allowance)",
        f"  2-Step daily {two:g}%  ({_usd(s['daily_two_step_allowance_usd'])}):  closed {s['daily_two_step_closed_max_used_pct']:.0f}%  |  live {s['daily_two_step_equity_max_used_pct']:.0f}%",
        f"  1-Step daily {one:g}%  ({_usd(s['daily_one_step_allowance_usd'])}):  closed {s['daily_one_step_closed_max_used_pct']:.0f}%  |  live {s['daily_one_step_equity_max_used_pct']:.0f}%",
        f"  days over 50% of the 1-Step allowance: closed {s['daily_one_step_closed_days_over_50pct']}  |  live {s['daily_one_step_equity_days_over_50pct']}",
        f"  breach days (1-Step): closed {s['daily_one_step_closed_breach_days']}  |  live {s['daily_one_step_equity_breach_days']}",
        f"  lowest equity vs start: {s['lowest_equity_pct_of_initial']:.2f}% (static limit -{s['static_total_limit_pct']:g}%)",
        f"  worst fall below the highest balance: {s['max_fall_below_highest_balance_pct']:.2f}% (1-Step trailing limit 10%)",
        "",
        "Days that showed a profit and gave it all back",
    ]
    for thr in ROUND_TRIP_THRESHOLDS_PCT:
        L.append(f"  reached +{thr:g}%: {s[f'days_peak_ge_{thr:g}pct']} days, closed at/below zero: {s[f'days_peak_ge_{thr:g}pct_closed_at_or_below_zero']}")
    L += ["", f"Best day = {s['best_day_share_of_total_profit_pct']:.0f}% of total profit (consistency rule: max 50%)",
          f"Most positions open at once: {s['max_positions_open_at_once']}", ""]
    if mc:
        L += [f"Monte Carlo ({cfg.n_sims:,} traders, same seed), Stage 1 pass / funded:",
              f"  worst point from closed trades: {mc['stage1_pass_rate_closed'] * 100:.1f}% / {mc['funded_rate_closed'] * 100:.1f}%",
              f"  worst point from live equity:   {mc['stage1_pass_rate_equity'] * 100:.1f}% / {mc['funded_rate_equity'] * 100:.1f}%"]
    ax.text(0.0, 1.0, _esc("\n".join(L)), va="top", ha="left", fontsize=9.5, family="DejaVu Sans")

    fig.text(0.5, 0.005, "Approximate: equity is rebuilt from 21 saved open-profit points per trade, so real tick-level dips can be deeper "
             "than shown. FTMO's daily limit is fixed at the start of each day and measured on equity.", ha="center", fontsize=9, style="italic")
    plt.tight_layout(rect=(0, 0.02, 1, 0.94))
    path = Path(out_dir) / f"{prefix}ftmo_equity_risk.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- entry point
def run_equity_risk(trades: pd.DataFrame, initial_capital: float, cfg: FtmoConfig, label: str, out_dir: Path | str,
                    title_suffix: str = "", window_id_col: str | None = None) -> Path | None:
    """Everything above for one phase: daily table + episodes + summary CSVs, the chart, and a console summary."""
    if not has_equity_data(trades):
        print("  Equity-aware analysis skipped: the trades file has no open-profit paths (re-run the backtest).")
        return None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    daily = daily_equity_table(trades, window_id_col)
    if daily.empty:
        print("  Equity-aware analysis skipped: no usable trades.")
        return None
    episodes = profit_reversal_episodes(trades, initial_capital, window_id_col)
    summary = risk_summary(daily, trades, initial_capital, cfg, window_id_col)
    mc = monte_carlo_comparison(daily, initial_capital, cfg)
    slug = title_suffix.replace(" ", "_").replace("-", "_").lower() if title_suffix else ""
    prefix = f"{label}_" + (f"{slug}_" if slug else "")
    title_bit = f" — {title_suffix}" if title_suffix else ""

    daily.to_csv(out_dir / f"{prefix}ftmo_equity_daily.csv", index=False)
    episodes.to_csv(out_dir / f"{prefix}ftmo_equity_reversals.csv", index=False)
    pd.DataFrame([{**summary, **mc}]).to_csv(out_dir / f"{prefix}ftmo_equity_summary.csv", index=False)
    path = plot_equity_risk(daily, episodes, summary, mc, cfg, label, out_dir, prefix, title_bit)

    print("  Equity-aware daily-limit check (worst point used of the daily allowance):")
    for name, lab in (("two_step", f"{cfg.stage1.max_daily_loss_pct:g}% (2-Step)"), ("one_step", f"{ONE_STEP_DAILY_PCT:g}% (1-Step)")):
        print(f"    {lab:<14} closed-trade view {summary[f'daily_{name}_closed_max_used_pct']:5.0f}% | live equity {summary[f'daily_{name}_equity_max_used_pct']:5.0f}%"
              f" | breach days {summary[f'daily_{name}_equity_breach_days']}")
    print(f"    Stage 1 pass rate: closed basis {mc['stage1_pass_rate_closed']:.1%} -> equity basis {mc['stage1_pass_rate_equity']:.1%}")
    print(f"FTMO equity-risk chart saved to {path}")
    return path
