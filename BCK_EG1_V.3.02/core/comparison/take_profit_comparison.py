"""Take profit ON vs OFF: does having a TP actually make more money?

For every strategy the SAME signals are backtested twice by the real engine -- once with the strategy's
config.json "enable_take_profit": true, once with false (everything else identical: lots, stops, broker,
account, lot scaling) -- and the two sets of trades are compared. This module never re-simulates anything
itself and never touches core logic; it only
  1. drives the existing toggle (RunPlan / run_backtest): a strategy's own config.json switch, plus root
     config.json's strategy_name and paths.output_root so the test runs write to their OWN results folder
     and never mix with real results. Every file it edits is saved first and restored afterwards, even if
     the run is interrupted (restore_if_interrupted undoes a crashed earlier attempt on the next start);
  2. reads the two result trees (compare_strategy) and writes charts + CSVs + a plain-language verdict.

Trades are PAIRED: the same signal fires in both runs (a take profit changes HOW a trade exits, not WHICH
signal trades), so each trade is matched by (symbol, bar_time, direction). That shows exactly what the TP
did to every trade it touched. Trades that exist in only one run (an earlier exit can free the account for a
later signal, or the other way round) are counted and kept in the totals, never dropped.

Output, like every other analysis of a strategy, lives inside THAT strategy's results folder:
    {output_root}/<strategy>_<account>_<id>/Take Profit Comparison/
        <phase>_tp_vs_no_tp.png, <phase>_paired_trades.csv, verdict.md
(the strategy's most recent real run; if it has none yet, inside its take-profit-ON test run). Only the
cross-strategy summary is outside any one strategy, in {comparisons_root}/Take Profit Comparison/summary/
(all_strategies_comparison.png, comparison_table.csv, verdict.md) -- the same place the other
cross-strategy comparison writes. Phases are in-sample (or backtest) and out-of-sample.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from core.config.config_loader import get_paths
from core.metrics.metrics import compute_all_metrics
from core.reporting import mpl_setup  # noqa: F401 -- Agg backend before pyplot
from core.reporting.money_format import abbrev_money
import core.reporting.winlong  # noqa: F401 -- long-path-safe savefig/to_csv
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPARISON_DIR_NAME = "Take Profit Comparison"
TEST_RESULTS_DIR_NAME = "Take Profit Test Runs"   # sibling of the real output_root's parent, never mixed with real results
BACKTEST_EXE = PROJECT_ROOT / "build" / "Release" / "03_multi_backtest_cli.exe"
BACKUP_DIR = PROJECT_ROOT / ".tp_compare_backup"

_ON, _OFF = "#27ae60", "#c0392b"
_JOIN_KEYS = ["symbol", "bar_time", "direction"]
_PHASES = {"in_sample": ("in_sample", "trades.csv"), "backtest": ("backtest", "trades.csv"),
           "out_of_sample": ("out_of_sample", "trades_out_of_sample.csv")}
_PHASE_TITLE = {"in_sample": "In-Sample", "backtest": "Backtest", "out_of_sample": "Out-of-Sample"}
_MIN_PAIRS_FOR_CI = 10
_EXIT_ORDER = ["Take profit", "Stop loss", "Daily hard close"]


# =========================================================================== config toggling
def registered_strategies() -> list[str]:
    return sorted(p.name for p in (PROJECT_ROOT / "strategies").iterdir() if (p / "config.json").exists())


def _root_config_path() -> Path:
    return PROJECT_ROOT / "config.json"


def _strategy_config_path(strategy: str) -> Path:
    return PROJECT_ROOT / "strategies" / strategy / "config.json"


def _sub_once(text: str, pattern: str, repl, what: str) -> str:
    new, n = re.subn(pattern, repl, text, count=0)
    if n != 1:
        raise RuntimeError(f"Expected exactly one {what} in the config, found {n} -- refusing to edit it automatically.")
    json.loads(new)  # still valid JSON, or fail before anything is written
    return new


def patched_root_config(text: str, strategy: str, output_root: Path) -> str:
    text = _sub_once(text, r'("strategy_name"\s*:\s*")[^"]*(")', lambda m: m.group(1) + strategy + m.group(2), "strategy_name")
    return _sub_once(text, r'("output_root"\s*:\s*")[^"]*(")',
                     lambda m: m.group(1) + str(output_root).replace("\\", "\\\\") + m.group(2), "paths.output_root")


def patched_strategy_config(text: str, take_profit_on: bool) -> str:
    return _sub_once(text, r'("enable_take_profit"\s*:\s*)(true|false)',
                     lambda m: m.group(1) + ("true" if take_profit_on else "false"), "enable_take_profit")


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tp.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _save_backups(paths: list[Path]) -> None:
    BACKUP_DIR.mkdir(exist_ok=True)
    index = {}
    for i, p in enumerate(paths):
        (BACKUP_DIR / f"{i}.bak").write_bytes(p.read_bytes())
        index[str(i)] = str(p)
    (BACKUP_DIR / "index.json").write_text(json.dumps(index), encoding="utf-8")


def restore_backups() -> bool:
    """Put every saved config back byte-for-byte. True if there was anything to restore."""
    idx = BACKUP_DIR / "index.json"
    if not idx.exists():
        return False
    for i, target in json.loads(idx.read_text(encoding="utf-8")).items():
        _atomic_write(Path(target), (BACKUP_DIR / f"{i}.bak").read_bytes())
    shutil.rmtree(BACKUP_DIR, ignore_errors=True)
    return True


def restore_if_interrupted() -> bool:
    """A previous run that was killed mid-way leaves its backups behind: undo it before doing anything."""
    if restore_backups():
        print("NOTE: a previous take-profit comparison was interrupted; your config files have been restored.", flush=True)
        return True
    return False


def test_roots() -> tuple[Path, Path]:
    """(output_root to write into config.json, where the engine then really puts the results). The test runs go
    in "Backtest Results/Take Profit Test Runs/<broker>", beside (never inside) the real results."""
    paths = get_paths()
    configured = Path(paths["output_root"]).parent / TEST_RESULTS_DIR_NAME
    return configured, configured / paths.get("broker", "")


@dataclass
class RunPlan:
    strategy: str
    take_profit_on: bool


def run_backtest(plan: RunPlan, configured_root: Path, results_root: Path, show_charts: bool = False) -> str:
    """Runs the portfolio backtest (03) once for this strategy with TP on or off. Returns the results folder name.
    The caller must hold the config backups (see run_all)."""
    root_cfg, strat_cfg = _root_config_path(), _strategy_config_path(plan.strategy)
    _atomic_write(root_cfg, patched_root_config(root_cfg.read_text(encoding="utf-8"), plan.strategy, configured_root).encode("utf-8"))
    _atomic_write(strat_cfg, patched_strategy_config(strat_cfg.read_text(encoding="utf-8"), plan.take_profit_on).encode("utf-8"))
    env = {k: v for k, v in os.environ.items() if k != "BCK_RUN_FOLDER"}
    args = [str(BACKTEST_EXE)] + ([] if show_charts else ["--no-charts"])
    t0 = time.time()
    proc = subprocess.run(args, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-25:])
        raise RuntimeError(f"{plan.strategy} (take profit {'ON' if plan.take_profit_on else 'OFF'}) failed with exit code "
                           f"{proc.returncode}. Last output:\n{tail}")
    latest = json.loads((results_root / "latest_run.json").read_text(encoding="utf-8"))
    print(f"  {plan.strategy}: take profit {'ON ' if plan.take_profit_on else 'OFF'} done in {time.time() - t0:.0f}s -> {latest[plan.strategy]}", flush=True)
    return latest[plan.strategy]


def run_all(strategies: list[str], show_charts: bool = False) -> tuple[dict[str, tuple[str, str]], Path]:
    """TP ON and OFF for every strategy. Configs are restored when this returns or fails.
    Returns ({strategy: (on_folder, off_folder)}, results_root)."""
    restore_if_interrupted()
    if not BACKTEST_EXE.exists():
        raise SystemExit(f"{BACKTEST_EXE} not found -- build the project first (Release).")
    configured, results_root = test_roots()
    touched = [_root_config_path()] + [_strategy_config_path(s) for s in strategies]
    _save_backups(touched)
    folders: dict[str, tuple[str, str]] = {}
    try:
        for s in strategies:
            on_f = run_backtest(RunPlan(s, True), configured, results_root, show_charts)
            off_f = run_backtest(RunPlan(s, False), configured, results_root, show_charts)
            folders[s] = (on_f, off_f)
    finally:
        restore_backups()
    return folders, results_root


# =========================================================================== finding runs already on disk
def _manifest(run_dir: Path) -> dict | None:
    try:
        return json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _tp_and_rest(m: dict) -> tuple[bool | None, str]:
    """(this run's enable_take_profit, a key of EVERYTHING ELSE that decides results). Two runs are a valid
    take-profit pair only if the key is identical and the switch differs."""
    sc = json.loads(json.dumps(m.get("settings", {}).get("strategy_config", {})))
    tp = sc.get("trading", {}).pop("enable_take_profit", None)
    rest = json.dumps({"config": m.get("settings", {}).get("config"), "strategy_config": sc,
                       "signals": m.get("signals_hash"), "specs": m.get("specs_hash")}, sort_keys=True)
    return (None if tp is None else bool(tp)), rest


def find_latest_pair(strategy: str, results_root: Path) -> tuple[str, str] | None:
    """The most recent (take-profit-ON folder, take-profit-OFF folder) pair of this strategy under results_root whose
    OTHER settings and signal files are identical -- read from each run's run_manifest.json."""
    runs = []
    for mf in results_root.glob("*/run_manifest.json"):
        m = _manifest(mf.parent)
        if not m or m.get("strategy") != strategy:
            continue
        tp, rest = _tp_and_rest(m)
        if tp is not None:
            runs.append((m.get("last_run", ""), tp, rest, m["folder"]))
    best = None
    for last_on, tp_on, rest_on, folder_on in runs:
        if not tp_on:
            continue
        for last_off, tp_off, rest_off, folder_off in runs:
            if not tp_off and rest_off == rest_on:
                key = min(last_on, last_off)
                if best is None or key > best[0]:
                    best = (key, folder_on, folder_off)
    return (best[1], best[2]) if best else None


@dataclass
class PairSpec:
    """One strategy's comparison: the take-profit-ON run folder, the OFF run folder, and where the output goes."""
    on_dir: Path
    off_dir: Path
    out_dir: Path


def pipeline_pair(strategy: str, real_root: Path, test_results_root: Path) -> PairSpec:
    """The pair behind the C++ pipeline's take profit step: the BASELINE run (this pipeline run's own folder in
    the real results, named by BCK_EG1's run folder variable) and the flipped run the step just made in the
    test tree. Which one is ON depends on how the strategy's own config.json was set for the baseline. Refuses
    (ValueError) unless the two really differ in the take profit switch alone."""
    from core.config.config_loader import get_run_folder_name
    base_dir = real_root / get_run_folder_name()
    m_base = _manifest(base_dir)
    if m_base is None or m_base.get("strategy") != strategy:
        raise ValueError(f"no run manifest for {strategy} at {base_dir}")
    try:
        other_name = json.loads((test_results_root / "latest_run.json").read_text(encoding="utf-8")).get(strategy)
    except (OSError, ValueError):
        other_name = None
    if not other_name:
        raise ValueError(f"no flipped take profit run recorded under {test_results_root}")
    other_dir = test_results_root / other_name
    m_other = _manifest(other_dir)
    if m_other is None:
        raise ValueError(f"no run manifest for the flipped run at {other_dir}")
    tp_base, rest_base = _tp_and_rest(m_base)
    tp_other, rest_other = _tp_and_rest(m_other)
    if tp_base is None or tp_other is None or tp_base == tp_other:
        raise ValueError("the two runs do not differ in enable_take_profit")
    if rest_base != rest_other:
        raise ValueError("the two runs differ in more than the take profit switch (settings or signal files changed in between)")
    on_dir, off_dir = (base_dir, other_dir) if tp_base else (other_dir, base_dir)
    return PairSpec(on_dir, off_dir, base_dir / COMPARISON_DIR_NAME)


# =========================================================================== reading trades
def load_phase_trades(run_dir: Path) -> dict[str, pd.DataFrame]:
    base = run_dir / "standard" / "MULTI_BACKTEST"
    phases: dict[str, pd.DataFrame] = {}
    for name in ("in_sample", "backtest"):
        f = base / _PHASES[name][0] / _PHASES[name][1]
        if f.exists():
            phases[name] = pd.read_csv(f)
            break
    f = base / "out_of_sample" / "trades_out_of_sample.csv"
    if f.exists():
        phases["out_of_sample"] = pd.read_csv(f)
    return phases


def initial_capital(trades: pd.DataFrame) -> float:
    return float(trades["capital_after"].iloc[0] - trades["pnl"].iloc[0])


def scorecard(trades: pd.DataFrame) -> dict:
    """Every number the comparison reports for one run's trades."""
    if trades.empty:
        return {"trades": 0}
    pnl = trades["pnl"].to_numpy(dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    reasons = trades["exit_reason"].value_counts() if "exit_reason" in trades.columns else pd.Series(dtype=int)
    m = compute_all_metrics(trades, initial_capital(trades))
    return {
        "trades": int(len(pnl)),
        "net_profit": float(pnl.sum()),
        "win_rate": float((pnl > 0).mean()),
        "avg_trade": float(pnl.mean()),
        "avg_win": float(wins.mean()) if wins.size else 0.0,
        "avg_loss": float(losses.mean()) if losses.size else 0.0,
        "profit_factor": float(m.get("profit_factor", np.nan)),
        "total_return": float(m.get("total_return", np.nan)),
        "sharpe_ratio": float(m.get("sharpe_ratio", np.nan)),
        "sortino_ratio": float(m.get("sortino_ratio", np.nan)),
        "max_drawdown_pct": float(m.get("max_drawdown_pct", np.nan)),
        "calmar_ratio": float(m.get("calmar_ratio", np.nan)),
        "tp_exits": int(reasons.get("Take profit", 0)),
        "sl_exits": int(reasons.get("Stop loss", 0)),
        "time_exits": int(reasons.get("Daily hard close", 0)),
    }


# =========================================================================== pairing
def pair_trades(on: pd.DataFrame, off: pd.DataFrame) -> pd.DataFrame:
    """One row per trade present in BOTH runs, matched by (symbol, bar_time, direction); a repeated key (two trades
    with the same signal moment) is matched in order. Columns: key, pnl_on/off, exit_on/off, diff = off - on."""
    def keyed(df: pd.DataFrame) -> pd.DataFrame:
        k = df[_JOIN_KEYS + ["pnl", "exit_reason"]].copy()
        k["_n"] = k.groupby(_JOIN_KEYS).cumcount()
        return k
    merged = keyed(on).merge(keyed(off), on=_JOIN_KEYS + ["_n"], suffixes=("_on", "_off"))
    merged = merged.rename(columns={"exit_reason_on": "exit_on", "exit_reason_off": "exit_off"}).drop(columns="_n")
    merged["diff"] = merged["pnl_off"] - merged["pnl_on"]
    return merged


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the TOTAL of `values` by resampling the pairs (nan if there are too few to say anything)."""
    if values.size < _MIN_PAIRS_FOR_CI:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    totals = rng.choice(values, size=(n_boot, values.size), replace=True).sum(axis=1)
    return float(np.percentile(totals, 2.5)), float(np.percentile(totals, 97.5))


def paired_summary(paired: pd.DataFrame, on: pd.DataFrame, off: pd.DataFrame) -> dict:
    tp_hit = paired["exit_on"] == "Take profit"
    d_hit, d_rest = paired.loc[tp_hit, "diff"].to_numpy(), paired.loc[~tp_hit, "diff"].to_numpy()
    lo, hi = bootstrap_ci(paired["diff"].to_numpy())
    return {
        "paired_trades": int(len(paired)),
        "only_in_on_run": int(len(on) - len(paired)),
        "only_in_off_run": int(len(off) - len(paired)),
        "tp_hit_trades": int(tp_hit.sum()),
        "tp_hit_off_minus_on_total": float(d_hit.sum()),
        "tp_hit_off_better_share": float((d_hit > 0).mean()) if d_hit.size else float("nan"),
        "other_trades_off_minus_on_total": float(d_rest.sum()),
        "all_paired_off_minus_on_total": float(paired["diff"].sum()),
        "all_paired_ci_low": lo,
        "all_paired_ci_high": hi,
    }


# =========================================================================== charts
def _usd(v: float) -> str:
    return ("-" if v < 0 else "") + abbrev_money(abs(v)).replace("$", "\\$")


def _better(a: float, b: float, higher_is_better: bool) -> str:
    if np.isnan(a) or np.isnan(b) or a == b:
        return ""
    return "ON" if (a > b) == higher_is_better else "OFF"


_TABLE_ROWS = [  # key, label, format, higher_is_better
    ("net_profit", "Net profit", "$", True), ("total_return", "Total return", "%", True), ("profit_factor", "Profit factor", "2", True),
    ("win_rate", "Win rate", "%", True), ("avg_trade", "Avg trade", "$", True), ("avg_win", "Avg win", "$", True),
    ("avg_loss", "Avg loss", "$", False), ("max_drawdown_pct", "Max drawdown", "%", False), ("sharpe_ratio", "Sharpe", "2", True),
    ("sortino_ratio", "Sortino", "2", True), ("trades", "Trades", "0", None),
]


def _fmt(v: float, kind: str) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    if kind == "$":
        return _usd(v)
    if kind == "%":
        return f"{v * 100:.1f}%" if abs(v) < 50 else f"{v:.1f}%"
    return f"{v:,.0f}" if kind == "0" else f"{v:.2f}"


def plot_strategy_phase(strategy: str, phase: str, on: pd.DataFrame, off: pd.DataFrame, card_on: dict, card_off: dict,
                        paired: pd.DataFrame, ps: dict, out_dir: Path) -> Path:
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 3)
    diff = card_on["net_profit"] - card_off["net_profit"]
    fig.suptitle(f"{strategy} — take profit ON vs OFF — {_PHASE_TITLE[phase]}\n"
                 f"net profit ON {_usd(card_on['net_profit'])}  |  OFF {_usd(card_off['net_profit'])}  |  "
                 f"{'ON' if diff > 0 else 'OFF'} is ahead by {_usd(abs(diff))}", fontsize=14, fontweight="bold")

    ax = fig.add_subplot(gs[0, 0])
    for df, color, name in ((on, _ON, "Take profit ON"), (off, _OFF, "Take profit OFF")):
        d = pd.to_datetime(df["date"])
        ax.plot(d, df["capital_after"], color=color, linewidth=1.5, label=name)
    ax.set_title("Account equity")
    ax.set_ylabel("Account balance ($)")
    ax.legend(fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    ax.axis("off")
    cells, colors = [], []
    for key, label, kind, hib in _TABLE_ROWS:
        a, b = card_on.get(key, np.nan), card_off.get(key, np.nan)
        win = _better(a, b, hib) if hib is not None else ""
        cells.append([label, _fmt(a, kind), _fmt(b, kind), win])
        colors.append(["white", "#d5f5e3" if win == "ON" else "white", "#fadbd8" if win == "OFF" else "white", "white"])
    tb = ax.table(cellText=cells, colLabels=["", "TP ON", "TP OFF", "better"], cellColours=colors, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 1.8)
    ax.set_title("Scorecard (green = ON better, red = OFF better)")

    ax = fig.add_subplot(gs[0, 2])
    x = np.arange(len(_EXIT_ORDER))
    for i, (card, color, name) in enumerate(((card_on, _ON, "ON"), (card_off, _OFF, "OFF"))):
        vals = [card["tp_exits"], card["sl_exits"], card["time_exits"]]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, color=color, label=f"TP {name}", edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["Take profit", "Stop loss", "Daily hard close"])
    ax.set_title("How trades ended")
    ax.set_ylabel("Trades")
    ax.legend(fontsize=9)
    ax.margins(y=0.15)

    ax = fig.add_subplot(gs[1, 0])
    sym = pd.DataFrame({"ON": on.groupby("symbol")["pnl"].sum(), "OFF": off.groupby("symbol")["pnl"].sum()}).fillna(0.0)
    xs = np.arange(len(sym))
    ax.bar(xs - 0.2, sym["ON"], 0.4, color=_ON, label="TP ON", edgecolor="white")
    ax.bar(xs + 0.2, sym["OFF"], 0.4, color=_OFF, label="TP OFF", edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(sym.index, rotation=30, ha="right")
    ax.set_title("Net profit by symbol")
    ax.set_ylabel("Net profit ($)")
    ax.legend(fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    hit = paired[paired["exit_on"] == "Take profit"]["diff"]
    if len(hit):
        ax.hist(hit, bins=min(40, max(8, len(hit) // 3)), color="#8e44ad", edgecolor="white", alpha=0.85)
        ax.axvline(0, color="black", linewidth=1)
        ax.axvline(hit.mean(), color="#2c3e50", linestyle="--", linewidth=1.5, label=f"average {_usd(hit.mean())}")
        ax.legend(fontsize=9)
        ax.set_xlabel("What the trade made WITHOUT the take profit, minus with it ($)\n"
                      "right of 0 = the TP cost money, left of 0 = the TP saved money")
        ax.set_ylabel("Trades that hit their take profit")
    else:
        ax.text(0.5, 0.5, "No trade hit its take profit", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(f"The {ps['tp_hit_trades']} trades that hit the TP: total {_usd(ps['tp_hit_off_minus_on_total'])} "
                 f"{'more' if ps['tp_hit_off_minus_on_total'] > 0 else 'less'} without it", fontsize=11)

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    lo, hi = ps["all_paired_ci_low"], ps["all_paired_ci_high"]
    ci = ("not enough paired trades for a range" if np.isnan(lo) else
          f"95% range for that difference: {_usd(lo)} to {_usd(hi)}\n"
          + ("-> the range excludes zero: unlikely to be luck of the draw." if (lo > 0 or hi < 0)
             else "-> the range includes zero: this sample cannot separate TP from no-TP."))
    lines = [
        "Reading this",
        "",
        f"{ps['paired_trades']} trades exist in both runs (same signal, matched one to one).",
        f"Only in the ON run: {ps['only_in_on_run']}   |   only in the OFF run: {ps['only_in_off_run']}",
        "(an earlier exit can free the account for a different later signal)",
        "",
        f"Trades that hit the TP: {ps['tp_hit_trades']}. Without the TP, "
        f"{ps['tp_hit_off_better_share'] * 100:.0f}% of them would have made more." if ps["tp_hit_trades"] else "No trade hit its TP.",
        f"Trades the TP never touched: net {_usd(ps['other_trades_off_minus_on_total'])} difference.",
        "",
        f"Everything paired, OFF minus ON: {_usd(ps['all_paired_off_minus_on_total'])}",
        ci,
        "",
        "One backtest path per setting, not a guarantee.",
    ]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=11)

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{phase}_tp_vs_no_tp.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_summary(table: pd.DataFrame, out_dir: Path) -> Path | None:
    if table.empty:
        return None
    phases = [p for p in ("in_sample", "backtest", "out_of_sample") if p in set(table["phase"])]
    metrics = [("net_profit", "Net profit ($)", True), ("profit_factor", "Profit factor", True), ("max_drawdown_pct", "Max drawdown (%)", False)]
    fig, axes = plt.subplots(len(phases), 3, figsize=(19, 5.5 * len(phases)), squeeze=False)
    fig.suptitle("Take profit ON vs OFF — every strategy", fontsize=15, fontweight="bold")
    for r, phase in enumerate(phases):
        sub = table[table["phase"] == phase].reset_index(drop=True)
        x = np.arange(len(sub))
        for c, (key, title, _) in enumerate(metrics):
            ax = axes[r, c]
            a, b = sub[f"{key}_on"].to_numpy(), sub[f"{key}_off"].to_numpy()
            if key == "max_drawdown_pct":
                a, b = a * 100.0, b * 100.0
            ba = ax.bar(x - 0.2, a, 0.4, color=_ON, label="TP ON", edgecolor="white")
            bb = ax.bar(x + 0.2, b, 0.4, color=_OFF, label="TP OFF", edgecolor="white")
            for bars, vals in ((ba, a), (bb, b)):
                for bar, v in zip(bars, vals):
                    txt = _usd(v) if key == "net_profit" else f"{v:.2f}"
                    ax.text(bar.get_x() + bar.get_width() / 2, v, txt, ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels([s.replace("_", "\n", 2) for s in sub["strategy"]], fontsize=8)
            ax.set_title(f"{title} — {_PHASE_TITLE[phase]}")
            ax.margins(y=0.2)
            if r == 0 and c == 0:
                ax.legend(fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "all_strategies_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# =========================================================================== verdict
def _side(r) -> str:
    d = r["net_profit_on"] - r["net_profit_off"]
    return "TIE" if abs(d) < 0.005 else ("ON" if d > 0 else "OFF")


def _with_provenance_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Tables saved by an older version of this module have no run-folder / warning columns."""
    table = table.copy()
    for col in ("on_folder", "off_folder", "warning"):
        if col not in table.columns:
            table[col] = "(not recorded)" if col != "warning" else ""
    return table


def verdict_text(table: pd.DataFrame) -> str:
    table = _with_provenance_columns(table)
    lines = ["# Take profit ON vs OFF", ""]
    warnings = sorted({w for w in table["warning"].fillna("") if w}) if "warning" in table.columns else []
    if warnings:
        lines += ["## WARNINGS", *[f"- {w}" for w in warnings], ""]
    lines += ["## Net profit, strategy by strategy", ""]
    wins = {"ON": 0, "OFF": 0, "TIE": 0}
    for _, r in table.iterrows():
        d = r["net_profit_on"] - r["net_profit_off"]
        side = _side(r)
        wins[side] += 1
        sig = ""
        if not np.isnan(r["ci_low"]):
            sig = " (range excludes zero)" if (r["ci_low"] > 0 or r["ci_high"] < 0) else " (range includes zero -- could be noise)"
        head = ("no difference" if side == "TIE" else f"take profit **{side}** is ahead by {abbrev_money(abs(d))}")
        lines.append(f"- **{r['strategy']}** {_PHASE_TITLE[r['phase']]}: {head} "
                     f"(ON {abbrev_money(r['net_profit_on'])}, OFF {abbrev_money(r['net_profit_off'])}); "
                     f"profit factor {r['profit_factor_on']:.2f} vs {r['profit_factor_off']:.2f}; "
                     f"max drawdown {r['max_drawdown_pct_on'] * 100:.1f}% vs {r['max_drawdown_pct_off'] * 100:.1f}%{sig}")
    n = len(table)
    lines += ["", "## Overall", "", f"Take profit ON ahead in **{wins['ON']} of {n}** strategy/phase comparisons, OFF in **{wins['OFF']}**"
              + (f", level in {wins['TIE']}." if wins["TIE"] else "."), ""]
    for s in table["strategy"].unique():
        sides = {_side(r) for _, r in table[table["strategy"] == s].iterrows()} - {"TIE"}
        if len(sides) > 1:
            lines.append(f"- {s}: in-sample and out-of-sample DISAGREE -- treat any conclusion for this strategy as weak.")
    lines += ["", "## How to read this", "",
              "- Same signals, same lots, same stops; only the take profit differs. Differences in trade count mean an earlier "
              "exit freed the account for a different later signal.",
              "- Each setting is ONE backtest path (use_priority=false adds a little tie-break noise between runs). A small "
              "gap, or a range that includes zero, is not evidence.",
              "- Out-of-sample is the fairer judge: nothing was tuned on it.", "", "## Runs compared", ""]
    for s, g in table.groupby("strategy"):
        lines.append(f"- {s}: ON `{g['on_folder'].iloc[0]}` | OFF `{g['off_folder'].iloc[0]}`")
    return "\n".join(lines) + "\n"


# =========================================================================== orchestration of the comparison itself
def compare_strategy(strategy: str, spec: PairSpec) -> list[dict]:
    on_phases, off_phases = load_phase_trades(spec.on_dir), load_phase_trades(spec.off_dir)
    rows = []
    for phase in [p for p in ("in_sample", "backtest", "out_of_sample") if p in on_phases and p in off_phases]:
        on, off = on_phases[phase], off_phases[phase]
        if on.empty or off.empty:
            continue
        c_on, c_off = scorecard(on), scorecard(off)
        warn = []
        if c_off["tp_exits"] > 0:
            warn.append(f"{strategy} {phase}: the TP-OFF run still has {c_off['tp_exits']} 'Take profit' exits -- the switch did not take effect.")
        if c_on["tp_exits"] == 0:
            warn.append(f"{strategy} {phase}: the TP-ON run has no 'Take profit' exits -- the signals may carry no take-profit price, so ON and OFF are the same test.")
        paired = pair_trades(on, off)
        ps = paired_summary(paired, on, off)
        spec.out_dir.mkdir(parents=True, exist_ok=True)
        paired.to_csv(spec.out_dir / f"{phase}_paired_trades.csv", index=False)
        plot_strategy_phase(strategy, phase, on, off, c_on, c_off, paired, ps, spec.out_dir)
        row = {"strategy": strategy, "phase": phase, "on_folder": spec.on_dir.name, "off_folder": spec.off_dir.name,
               "warning": " ".join(warn)}
        row.update({f"{k}_on": v for k, v in c_on.items()})
        row.update({f"{k}_off": v for k, v in c_off.items()})
        row.update(ps)
        row["ci_low"], row["ci_high"] = ps["all_paired_ci_low"], ps["all_paired_ci_high"]
        rows.append(row)
    return rows


def print_verdict(table: pd.DataFrame) -> None:
    """The plain answer, in the terminal."""
    if table.empty:
        print("\nNo comparable trades found.")
        return
    print("\n=== TAKE PROFIT: ON vs OFF (net profit) ===")
    wins = {"ON": 0, "OFF": 0, "TIE": 0}
    for _, r in table.iterrows():
        d = r["net_profit_on"] - r["net_profit_off"]
        side = _side(r)
        wins[side] += 1
        verdict = ("no difference" if side == "TIE" else
                   f"{'take profit ON' if side == 'ON' else 'NO take profit'} better by {abbrev_money(abs(d))}")
        print(f"  {r['strategy']:<34} {_PHASE_TITLE[r['phase']]:<14} ON {abbrev_money(r['net_profit_on']):>10}  "
              f"OFF {abbrev_money(r['net_profit_off']):>10}   -> {verdict}")
    n = len(table)
    print(f"\n  Take profit ON ahead in {wins['ON']} of {n}, OFF ahead in {wins['OFF']} of {n}"
          + (f", level in {wins['TIE']}." if wins["TIE"] else "."))


def strategy_output_dir(strategy: str, on_folder: str, results_root: Path, real_results_root: Path) -> Path:
    """Inside the strategy's own results folder: its most recent REAL run (latest_run.json of the real output
    root) if there is one, else its take-profit-ON test run."""
    try:
        latest = json.loads((real_results_root / "latest_run.json").read_text(encoding="utf-8")).get(strategy)
    except (OSError, ValueError):
        latest = None
    if latest and (real_results_root / latest).is_dir():
        return real_results_root / latest / COMPARISON_DIR_NAME
    return results_root / on_folder / COMPARISON_DIR_NAME


def pairs_from_folders(folders: dict[str, tuple[str, str]], results_root: Path, real_results_root: Path) -> dict[str, PairSpec]:
    """Pairs for the stand-alone script, where both runs are in the test tree (results_root)."""
    return {s: PairSpec(results_root / on_f, results_root / off_f, strategy_output_dir(s, on_f, results_root, real_results_root))
            for s, (on_f, off_f) in folders.items()}


def rebuild_summary(real_results_root: Path, comparisons_root: Path | None = None,
                    fresh: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """The cross-strategy summary (chart, table, verdict), from the MOST RECENT take profit comparison of every
    strategy: each strategy's own table lives in its results folder, so a pipeline run for one strategy
    refreshes only that strategy's rows and keeps the others'. `fresh` are tables just computed this call
    (used when a strategy has no real results folder to hold its table)."""
    summary_dir = (comparisons_root or Path(get_paths()["comparisons_root"])) / COMPARISON_DIR_NAME / "summary"
    tables: dict[str, pd.DataFrame] = {}
    try:
        latest = json.loads((real_results_root / "latest_run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        latest = {}
    for strategy, folder in latest.items():
        f = real_results_root / folder / COMPARISON_DIR_NAME / "comparison_table.csv"
        if f.exists():
            tables[strategy] = pd.read_csv(f)
    tables.update(fresh or {})
    if not tables:
        return pd.DataFrame()
    table = pd.concat([_with_provenance_columns(tables[s]) for s in sorted(tables)], ignore_index=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(summary_dir / "comparison_table.csv", index=False)
    plot_summary(table, summary_dir)
    (summary_dir / "verdict.md").write_text(verdict_text(table), encoding="utf-8")
    return table


def compare_pairs(pairs: dict[str, PairSpec], comparisons_root: Path | None = None,
                  real_results_root: Path | None = None) -> pd.DataFrame:
    """Compare every pair, write each strategy's files into its own results folder, refresh the cross-strategy
    summary. Returns the rows computed in THIS call."""
    real_root = real_results_root or Path(get_paths()["output_root"])
    fresh: dict[str, pd.DataFrame] = {}
    for strategy, spec in pairs.items():
        rows = compare_strategy(strategy, spec)
        if not rows:
            print(f"  {strategy}: no phase has trades in both runs -- nothing to compare", flush=True)
            continue
        t = pd.DataFrame(rows)
        t.to_csv(spec.out_dir / "comparison_table.csv", index=False)
        (spec.out_dir / "verdict.md").write_text(verdict_text(t), encoding="utf-8")
        fresh[strategy] = t
    summary = rebuild_summary(real_root, comparisons_root, fresh)
    for w in sorted({w for t in fresh.values() for w in t["warning"].fillna("") if w}):
        print(f"!! {w}", flush=True)
    print("\nTake profit comparison written inside each strategy's results folder:", flush=True)
    for strategy in fresh:
        print(f"  {strategy}: {pairs[strategy].out_dir}", flush=True)
    if not summary.empty:
        print(f"Cross-strategy summary: {(comparisons_root or Path(get_paths()['comparisons_root'])) / COMPARISON_DIR_NAME / 'summary'}", flush=True)
    return pd.concat(fresh.values(), ignore_index=True) if fresh else pd.DataFrame()
