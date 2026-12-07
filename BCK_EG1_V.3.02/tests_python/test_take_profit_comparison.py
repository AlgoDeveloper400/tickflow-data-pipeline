"""Checks for core/comparison/take_profit_comparison.py (the take-profit ON vs OFF test). Expected numbers are
worked out by hand from tiny trade sets. The config-editing checks matter most: the test must never leave a
config file changed.

    python tests_python/test_take_profit_comparison.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from core.comparison import take_profit_comparison as tpc

failures = 0
checks = 0


def check(cond, what):
    global failures, checks
    checks += 1
    if not cond:
        failures += 1
        print(f"  FAIL: {what}")


def near(got, want, what, tol=1e-9):
    check(abs(got - want) <= tol, f"{what} -- got {got!r}, expected {want!r}")


def trades(rows, start=1000.0):
    """rows: (date, symbol, direction, bar_time, pnl, exit_reason)."""
    df = pd.DataFrame(rows, columns=["date", "symbol", "direction", "bar_time", "pnl", "exit_reason"])
    df["capital_after"] = start + df["pnl"].cumsum()
    return df


def config_editing() -> None:
    real_root = (tpc.PROJECT_ROOT / "config.json").read_text(encoding="utf-8")
    real_strat = (tpc._strategy_config_path("sample_momentum")).read_text(encoding="utf-8")

    on = tpc.patched_strategy_config(real_strat, True)
    off = tpc.patched_strategy_config(real_strat, False)
    check(json.loads(on)["trading"]["enable_take_profit"] is True, "patched ON reads back true")
    check(json.loads(off)["trading"]["enable_take_profit"] is False, "patched OFF reads back false")
    check(tpc.patched_strategy_config(off, True) == on, "OFF then ON is exactly the ON text again")
    a, b = on.splitlines(), off.splitlines()
    check(len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1, "only ONE line differs between ON and OFF")

    patched = tpc.patched_root_config(real_root, "Some_Strategy", Path(r"C:\x\Test Runs"))
    j0, j1 = json.loads(real_root), json.loads(patched)
    check(j1["strategy_name"] == "Some_Strategy" and j1["paths"]["output_root"] == r"C:\x\Test Runs", "root config: strategy and output root set")
    j0["strategy_name"], j0["paths"]["output_root"] = j1["strategy_name"], j1["paths"]["output_root"]
    check(j0 == j1, "root config: nothing else changed")

    try:
        tpc._sub_once('{"enable_take_profit": true, "x": {"enable_take_profit": false}}', r'("enable_take_profit"\s*:\s*)(true|false)', lambda m: m.group(0), "enable_take_profit")
        check(False, "two matches must be refused")
    except RuntimeError:
        check(True, "two matches are refused instead of guessing")
    try:
        tpc._sub_once('{"a": 1}', r'("enable_take_profit"\s*:\s*)(true|false)', lambda m: m.group(0), "enable_take_profit")
        check(False, "zero matches must be refused")
    except RuntimeError:
        check(True, "zero matches are refused")


def backup_and_restore() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="tp_test_"))
    old_dir = tpc.BACKUP_DIR
    tpc.BACKUP_DIR = tmp / "backup"
    try:
        f1, f2 = tmp / "a.json", tmp / "b.json"
        f1.write_bytes(b'{"x": 1}\r\n'), f2.write_bytes(b'{"y": 2}')
        check(tpc.restore_if_interrupted() is False, "nothing to restore on a clean start")
        tpc._save_backups([f1, f2])
        f1.write_bytes(b"CHANGED"), f2.write_bytes(b"CHANGED TOO")
        # a crash here leaves the backups behind -- the next start must undo it
        check(tpc.restore_if_interrupted() is True, "an interrupted earlier run is detected")
        check(f1.read_bytes() == b'{"x": 1}\r\n' and f2.read_bytes() == b'{"y": 2}', "files restored byte for byte")
        check(not tpc.BACKUP_DIR.exists(), "backup folder removed after restoring")
        check(tpc.restore_if_interrupted() is False, "and not restored twice")
    finally:
        tpc.BACKUP_DIR = old_dir
        shutil.rmtree(tmp, ignore_errors=True)


def pairing_and_scorecard() -> None:
    d = "2024-01-02"
    on = trades([(d, "US30", "buy", "t1", 20.0, "Take profit"), (d, "XAUUSD", "sell", "t2", -10.0, "Stop loss"),
                 (d, "WTI", "buy", "t3", 5.0, "Daily hard close")])
    off = trades([(d, "US30", "buy", "t1", 35.0, "Daily hard close"), (d, "XAUUSD", "sell", "t2", -10.0, "Stop loss"),
                  (d, "WTI", "buy", "t3", 5.0, "Daily hard close"), (d, "BTCUSD", "buy", "t4", 7.0, "Daily hard close")])
    p = tpc.pair_trades(on, off)
    check(len(p) == 3, "three trades exist in both runs")
    near(float(p.loc[p["symbol"] == "US30", "diff"].iloc[0]), 15.0, "US30: 35 without TP minus 20 with it")
    near(float(p["diff"].sum()), 15.0, "total difference over the pairs")
    ps = tpc.paired_summary(p, on, off)
    check(ps["only_in_off_run"] == 1 and ps["only_in_on_run"] == 0, "one trade only in the OFF run")
    check(ps["tp_hit_trades"] == 1, "one TP hit")
    near(ps["tp_hit_off_minus_on_total"], 15.0, "TP cost 15 on the trade that hit it")
    near(ps["tp_hit_off_better_share"], 1.0, "every TP-hit trade would have made more without it")
    near(ps["other_trades_off_minus_on_total"], 0.0, "the untouched trades are identical")
    check(np.isnan(ps["all_paired_ci_low"]), "3 pairs are too few for a range")

    dup_on = trades([(d, "US30", "buy", "t1", 1.0, "Stop loss"), (d, "US30", "buy", "t1", 2.0, "Take profit")])
    dup_off = trades([(d, "US30", "buy", "t1", 10.0, "Stop loss"), (d, "US30", "buy", "t1", 20.0, "Daily hard close")])
    q = tpc.pair_trades(dup_on, dup_off)
    check(q["diff"].tolist() == [9.0, 18.0], f"repeated keys are matched in order, got {q['diff'].tolist()}")

    card = tpc.scorecard(trades([(d, "A", "buy", "1", 10.0, "Take profit"), (d, "A", "buy", "2", -5.0, "Stop loss"),
                                 (d, "A", "buy", "3", 20.0, "Daily hard close"), (d, "A", "buy", "4", -10.0, "Stop loss")]))
    near(card["net_profit"], 15.0, "net profit")
    near(card["win_rate"], 0.5, "win rate")
    near(card["avg_win"], 15.0, "average win")
    near(card["avg_loss"], -7.5, "average loss")
    near(card["profit_factor"], 30.0 / 15.0, "profit factor 30 / 15")
    check((card["tp_exits"], card["sl_exits"], card["time_exits"]) == (1, 2, 1), "exit counts")

    near(tpc.bootstrap_ci(np.full(12, 5.0))[0], 60.0, "a constant sample has a zero-width range (low)")
    near(tpc.bootstrap_ci(np.full(12, 5.0))[1], 60.0, "a constant sample has a zero-width range (high)")


def finding_runs() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="tp_runs_"))
    try:
        def manifest(folder, tp, last, other="X", signals="S", strategy="Strat"):
            d = tmp / folder
            d.mkdir()
            (d / "run_manifest.json").write_text(json.dumps({
                "strategy": strategy, "folder": folder, "last_run": last, "signals_hash": signals, "specs_hash": "P",
                "settings": {"config": {"lots": other}, "strategy_config": {"trading": {"enable_take_profit": tp, "stop": 1}}}}))
        manifest("old_on", True, "2026-01-01")
        manifest("old_off", False, "2026-01-02")
        manifest("new_on", True, "2026-03-01")
        manifest("new_off", False, "2026-03-02")
        manifest("odd_off", False, "2026-04-01", other="DIFFERENT")        # same strategy, but another setting changed
        manifest("sig_off", False, "2026-05-01", signals="DIFFERENT")     # signal files changed
        manifest("other_on", True, "2026-06-01", strategy="Other")
        check(tpc.find_latest_pair("Strat", tmp) == ("new_on", "new_off"), f"newest matching ON/OFF pair, got {tpc.find_latest_pair('Strat', tmp)}")
        check(tpc.find_latest_pair("Missing", tmp) is None, "no pair for an unknown strategy")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def end_to_end() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="tp_e2e_"))
    try:
        rr, comp = tmp / "results", tmp / "comparisons"
        rng = np.random.default_rng(1)

        def write_run(folder, strategy_rows_in, strategy_rows_oos):
            base = rr / folder / "standard" / "MULTI_BACKTEST"
            for sub, name, rows in (("in_sample", "trades.csv", strategy_rows_in), ("out_of_sample", "trades_out_of_sample.csv", strategy_rows_oos)):
                (base / sub).mkdir(parents=True)
                trades(rows).to_csv(base / sub / name, index=False)

        def rows(n, tp):
            out = []
            for i in range(n):
                sym = ["US30", "XAUUSD"][i % 2]
                hit = tp and i % 3 == 0
                pnl = 30.0 if hit else float(rng.normal(2, 12))
                out.append((f"2024-01-{1 + i % 28:02d}", sym, "buy", f"b{i}", pnl, "Take profit" if hit else "Daily hard close"))
            return out

        # Good strategy: ON and OFF have the same trades, TP trades earn less without it
        on_rows, off_rows = rows(60, True), rows(60, False)
        write_run("Good_on", on_rows, on_rows[:30])
        write_run("Good_off", on_rows[:0] + [(r[0], r[1], r[2], r[3], r[4] * 1.4 if r[5] == "Take profit" else r[4], "Daily hard close") for r in on_rows],
                  [(r[0], r[1], r[2], r[3], r[4] * 1.4 if r[5] == "Take profit" else r[4], "Daily hard close") for r in on_rows[:30]])
        # Broken switch: the OFF run still shows Take profit exits
        write_run("Bad_on", on_rows, on_rows[:30])
        write_run("Bad_off", on_rows, on_rows[:30])

        # "Good" has a real run folder (its most recent), "Bad" has none -> its ON test run holds the output
        real = tmp / "real"
        (real / "Good_real_run").mkdir(parents=True)
        (real / "latest_run.json").write_text(json.dumps({"Good": "Good_real_run"}))
        pairs = tpc.pairs_from_folders({"Good": ("Good_on", "Good_off"), "Bad": ("Bad_on", "Bad_off")}, rr, real)
        table = tpc.compare_pairs(pairs, comp, real)
        base = comp / tpc.COMPARISON_DIR_NAME
        good_dir = real / "Good_real_run" / tpc.COMPARISON_DIR_NAME
        bad_dir = rr / "Bad_on" / tpc.COMPARISON_DIR_NAME
        check((good_dir / "in_sample_tp_vs_no_tp.png").exists() and (good_dir / "out_of_sample_paired_trades.csv").exists()
              and (good_dir / "verdict.md").exists(), "a strategy's charts and verdict go inside its own real results folder")
        check((bad_dir / "in_sample_tp_vs_no_tp.png").exists(), "with no real run yet, they go inside its take-profit-ON run folder")
        check(not (base / "Good").exists() and not (base / "Bad").exists(), "no per-strategy folders in the comparisons area")
        check("did not take effect" in (bad_dir / "verdict.md").read_text(encoding="utf-8")
              and "did not take effect" not in (good_dir / "verdict.md").read_text(encoding="utf-8"),
              "each strategy's own verdict carries only its own warnings")
        check(len(table) == 4, f"two strategies x two phases, got {len(table)}")
        check((base / "summary" / "verdict.md").exists() and (base / "summary" / "comparison_table.csv").exists()
              and (base / "summary" / "all_strategies_comparison.png").exists(), "summary files written")
        verdict = (base / "summary" / "verdict.md").read_text(encoding="utf-8")
        check("Bad in_sample" in verdict and "did not take effect" in verdict, "a TP switch that did nothing is flagged loudly")
        good = table[table["strategy"] == "Good"].set_index("phase")
        check(bool((good["net_profit_off"] > good["net_profit_on"]).all()), "the OFF run, made to earn more on TP trades, shows ahead")
        check(int(good.loc["in_sample", "tp_hit_trades"]) == 20, "20 of 60 trades hit the TP")
        tpc.print_verdict(table)
        tie = table[table["strategy"] == "Bad"].copy()
        check("no difference" in tpc.verdict_text(tie.assign(net_profit_off=tie["net_profit_on"])),
              "equal results are reported as no difference, not as a win for either side")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write_manifest(root: Path, folder: str, tp, strategy="Strat", other="X", signals="S", last="2026-01-01"):
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / "run_manifest.json").write_text(json.dumps({
        "strategy": strategy, "folder": folder, "last_run": last, "signals_hash": signals, "specs_hash": "P",
        "settings": {"config": {"lots": other}, "strategy_config": {"trading": {"enable_take_profit": tp, "stop": 1}}}}))


def pipeline_pairing() -> None:
    """The C++ pipeline's case: baseline = the real results folder named by BCK_RUN_FOLDER, flipped run = the test tree."""
    import os
    tmp = Path(tempfile.mkdtemp(prefix="tp_pipe_"))
    old_env = os.environ.get("BCK_RUN_FOLDER")
    try:
        real, test = tmp / "real", tmp / "test"
        os.environ["BCK_RUN_FOLDER"] = "S_base"
        _write_manifest(real, "S_base", True, strategy="S")
        _write_manifest(test, "S_flip", False, strategy="S")
        (test / "latest_run.json").write_text(json.dumps({"S": "S_flip"}))
        spec = tpc.pipeline_pair("S", real, test)
        check(spec.on_dir == real / "S_base" and spec.off_dir == test / "S_flip", "baseline with TP on -> baseline is ON, flipped run is OFF")
        check(spec.out_dir == real / "S_base" / tpc.COMPARISON_DIR_NAME, "output goes inside the baseline's own results folder")

        _write_manifest(real, "S_base", False, strategy="S")
        _write_manifest(test, "S_flip", True, strategy="S")
        spec = tpc.pipeline_pair("S", real, test)
        check(spec.on_dir == test / "S_flip" and spec.off_dir == real / "S_base", "baseline with TP off -> the flipped run is the ON side")

        for what, mutate in (("settings changed in between", lambda: _write_manifest(test, "S_flip", True, strategy="S", other="DIFFERENT")),
                             ("signal files changed", lambda: _write_manifest(test, "S_flip", True, strategy="S", signals="DIFFERENT")),
                             ("same TP switch in both", lambda: _write_manifest(test, "S_flip", False, strategy="S"))):
            _write_manifest(real, "S_base", False, strategy="S")
            _write_manifest(test, "S_flip", True, strategy="S")
            mutate()
            try:
                tpc.pipeline_pair("S", real, test)
                check(False, f"must refuse when {what}")
            except ValueError:
                check(True, f"refuses when {what}")
        (test / "latest_run.json").unlink()
        try:
            tpc.pipeline_pair("S", real, test)
            check(False, "must refuse with no flipped run recorded")
        except ValueError:
            check(True, "refuses when no flipped run was recorded")
    finally:
        if old_env is None:
            os.environ.pop("BCK_RUN_FOLDER", None)
        else:
            os.environ["BCK_RUN_FOLDER"] = old_env
        shutil.rmtree(tmp, ignore_errors=True)


def summary_rebuild() -> None:
    """The cross-strategy summary is built from every strategy's most recent table: refreshing one strategy keeps the others."""
    tmp = Path(tempfile.mkdtemp(prefix="tp_sum_"))
    try:
        real, comp = tmp / "real", tmp / "comp"

        def table(strategy, on_pnl, off_pnl):
            row = {"strategy": strategy, "phase": "in_sample", "on_folder": "a", "off_folder": "b", "warning": "",
                   "net_profit_on": on_pnl, "net_profit_off": off_pnl, "profit_factor_on": 2.0, "profit_factor_off": 1.5,
                   "max_drawdown_pct_on": 0.1, "max_drawdown_pct_off": 0.2, "ci_low": float("nan"), "ci_high": float("nan")}
            return pd.DataFrame([row])

        (real / "A_run" / tpc.COMPARISON_DIR_NAME).mkdir(parents=True)
        table("A", 100.0, 50.0).to_csv(real / "A_run" / tpc.COMPARISON_DIR_NAME / "comparison_table.csv", index=False)
        (real / "latest_run.json").write_text(json.dumps({"A": "A_run", "NoTable": "missing"}))
        out = tpc.rebuild_summary(real, comp, {"B": table("B", 10.0, 70.0)})
        check(sorted(out["strategy"]) == ["A", "B"], f"A (from its own folder) and B (fresh) both in the summary, got {sorted(out['strategy'])}")
        check((comp / tpc.COMPARISON_DIR_NAME / "summary" / "verdict.md").exists()
              and (comp / tpc.COMPARISON_DIR_NAME / "summary" / "all_strategies_comparison.png").exists(), "summary files written")
        out2 = tpc.rebuild_summary(real, comp, {"A": table("A", 1.0, 2.0)})
        near(float(out2.loc[out2["strategy"] == "A", "net_profit_on"].iloc[0]), 1.0, "a fresh table replaces that strategy's older rows")
        check(tpc.rebuild_summary(tmp / "none", comp, None).empty, "nothing anywhere -> empty, no crash")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    for fn in (config_editing, backup_and_restore, pairing_and_scorecard, finding_runs, pipeline_pairing, summary_rebuild, end_to_end):
        fn()
    print(f"take_profit_comparison: {checks - failures}/{checks} checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
