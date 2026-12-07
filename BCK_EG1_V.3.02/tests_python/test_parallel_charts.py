"""Checks for core/reporting/parallel_charts.py -- the runner that draws independent charts on several CPU cores.
Tasks here are standard-library calls (print, math.sqrt, int) so no chart stack is needed. The decisive property: the
parallel run prints exactly what the one-at-a-time run prints, in the same order, and fails the same way.

    python tests_python/test_parallel_charts.py
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.reporting.parallel_charts as pc
from core.reporting.parallel_charts import Plan, Task, run_plans

failures = 0
checks = 0


def check(cond, what):
    global failures, checks
    checks += 1
    if not cond:
        failures += 1
        print(f"  FAIL: {what}")


def run_captured(plans, workers):
    buf = io.StringIO()
    err = None
    with contextlib.redirect_stdout(buf):
        try:
            run_plans(plans, workers=workers)
        except Exception as exc:  # noqa: BLE001
            err = exc
    return buf.getvalue(), err


def say(text):
    return Task("builtins", "print", (text,))


def make_plans(seen):
    """Three groups; the middle one has a finish step that needs its tasks' return values."""
    def finish(values):
        seen.append(values)
        print(f"finish got {values}")
    return [
        Plan([say("group A: 1"), say("group A: 2")]),
        Plan([Task("math", "sqrt", (16,)), say("group B: after sqrt"), Task("math", "sqrt", (81,))], finish),
        Plan([say("group C")]),
    ]


def main() -> int:
    # ---- the output of the parallel run equals the sequential run, in order ----
    seq_seen, par_seen = [], []
    seq_text, seq_err = run_captured(make_plans(seq_seen), workers=1)
    par_text, par_err = run_captured(make_plans(par_seen), workers=3)
    check(seq_err is None and par_err is None, f"no errors, got {seq_err!r} / {par_err!r}")
    expected = "group A: 1\ngroup A: 2\ngroup B: after sqrt\nfinish got [4.0, None, 9.0]\ngroup C\n"
    check(seq_text == expected, f"sequential output, got {seq_text!r}")
    check(par_text == expected, f"parallel output is identical and in order, got {par_text!r}")
    check(seq_seen == par_seen == [[4.0, None, 9.0]], f"finish step receives every task's return value in order: {par_seen}")

    # ---- a failing chart: the others are still drawn, then the run fails naming the chart ----
    plans = [Plan([say("before")]), Plan([Task("builtins", "int", ("not a number",)), say("same group, later")]), Plan([say("after")])]
    text, err = run_captured(plans, workers=3)
    check(isinstance(err, RuntimeError) and "builtins.int" in str(err) and "ValueError" in str(err),
          f"a failing task raises, naming it, got {err!r}")
    check("before" in text and "after" in text and "same group, later" in text, f"every other chart is still drawn, got {text!r}")

    fin = []
    plans = [Plan([Task("builtins", "int", ("x",))], finish=lambda v: fin.append(v))]
    run_captured(plans, workers=2)
    check(fin == [], "the finish step does not run for a group that failed")

    # ---- a single task / one worker never starts a pool ----
    started = []
    real_get = pc._get_pool
    pc._get_pool = lambda n: started.append(n) or real_get(n)
    text, err = run_captured([Plan([say("solo")])], workers=4)
    check(text == "solo\n" and err is None and not started, "one task runs in-process, no pool")
    text, err = run_captured([Plan([say("a"), say("b")])], workers=1)
    check(text == "a\nb\n" and not started, "workers=1 runs in-process, no pool")

    # ---- the pool is created once and reused ----
    started.clear()
    run_captured([Plan([say("x"), say("y")])], workers=2)
    run_captured([Plan([say("x"), say("y")])], workers=2)
    check(len(started) == 2, "the pool is requested on each parallel call ...")
    pools = {id(real_get(2)) for _ in range(3)}
    check(len(pools) == 1, "... and every request returns the same process-wide pool")
    pc._get_pool = real_get

    # ---- if the pool cannot work, everything is drawn one at a time instead ----
    def broken(n):
        raise OSError("no processes available")
    pc._get_pool = broken
    text, err = run_captured([Plan([say("fallback 1"), say("fallback 2")])], workers=3)
    check(err is None and "fallback 1" in text and "fallback 2" in text and "drawing one at a time" in text,
          f"a broken pool falls back to sequential drawing with a notice, got {text!r}")
    pc._get_pool = real_get

    # ---- worker count: env override, sane defaults ----
    old = os.environ.get("BCK_CHART_WORKERS")
    try:
        os.environ["BCK_CHART_WORKERS"] = "1"
        check(pc.default_workers() == 1, "BCK_CHART_WORKERS=1 forces one at a time")
        os.environ["BCK_CHART_WORKERS"] = "5"
        check(pc.default_workers() == 5, "BCK_CHART_WORKERS=5 is honoured")
        os.environ["BCK_CHART_WORKERS"] = "junk"
        check(2 <= pc.default_workers() <= pc.MAX_DEFAULT_WORKERS, "a bad value falls back to the default")
        os.environ.pop("BCK_CHART_WORKERS")
        check(2 <= pc.default_workers() <= pc.MAX_DEFAULT_WORKERS, f"default is between 2 and {pc.MAX_DEFAULT_WORKERS}")
    finally:
        if old is None:
            os.environ.pop("BCK_CHART_WORKERS", None)
        else:
            os.environ["BCK_CHART_WORKERS"] = old

    # ---- warm_up with one worker is a no-op ----
    started.clear()
    pc._get_pool = lambda n: started.append(n) or real_get(n)
    pc.warm_up(workers=1)
    check(not started, "warm_up(1) does nothing")
    pc._get_pool = real_get

    pc._shutdown_pool()
    print(f"parallel_charts: {checks - failures}/{checks} checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
