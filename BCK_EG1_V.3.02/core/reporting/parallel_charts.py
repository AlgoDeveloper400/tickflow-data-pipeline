"""Draw independent charts on several CPU cores, with the same files and the same console output as drawing them one
at a time.

A chart run is a list of Plans (one per chart group, in the order they have always been drawn); a Plan is a list of
Tasks, each one module-level function call that writes its own files and touches nothing shared. run_plans() hands the
tasks to a pool of worker PROCESSES (matplotlib is not thread-safe), collects what each one printed, and replays that
text in the original order -- so the console reads exactly as before -- then runs each plan's `finish` step (the one
summary print that needs the results of the whole group) in this process.

Safety valves, because this runs at the end of every long backtest:
  - BCK_CHART_WORKERS=1 (or a single task) draws in this process, one chart at a time, exactly as before.
  - If the worker pool itself cannot start or dies (memory pressure, a killed worker), everything is redrawn
    sequentially instead of losing the charts.
  - A chart that raises still fails the run, as before -- but only after every other chart has been drawn, and the
    error names the chart that failed.
Starting a worker costs real time (each one has to import numpy, pandas and matplotlib -- about 10 s of CPU on a slow
laptop), so the pool is created once per process and reused, and warm_up() can start it at the very top of a script
so the workers import while the main process is still loading its own data.
Workers default to the number of physical-ish cores (half the logical CPUs, 2 to 6): the drawing is CPU-bound, extra
workers only add start-up work, and the parent engine process can be holding a large tick cache while charts draw.
"""

from __future__ import annotations

import atexit
import contextlib
import importlib
import io
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Any, Callable

MAX_DEFAULT_WORKERS = 6


@dataclass
class Task:
    """One call of module.func(*args, **kwargs); the module is imported by name inside the worker."""
    module: str
    func: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.module}.{self.func}"


@dataclass
class Plan:
    tasks: list[Task]
    finish: Callable[[list[Any]], None] | None = None  # runs here, after this plan's tasks, with their return values
    result: Any = None  # whatever the caller wants back (e.g. the main PNG's path)


def default_workers() -> int:
    raw = os.environ.get("BCK_CHART_WORKERS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return max(2, min((os.cpu_count() or 2) // 2, MAX_DEFAULT_WORKERS))


_POOL: ProcessPoolExecutor | None = None


def _shutdown_pool() -> None:
    global _POOL
    if _POOL is not None:
        _POOL.shutdown(wait=False, cancel_futures=True)
        _POOL = None


def _get_pool(n: int) -> ProcessPoolExecutor:
    """The process-wide worker pool, created on first use and kept for later calls."""
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=n)
        atexit.register(_shutdown_pool)
    return _POOL


def _warm() -> int:
    """Runs in a worker: import everything a chart task needs, so the real tasks start with warm modules."""
    import core.reporting.winlong  # noqa: F401
    for module in ("core.reporting.trade_analysis", "core.reporting.drawdown_recovery", "core.reporting.trade_swing",
                   "core.reporting.monthly_recovery", "core.reporting.regime_analysis", "core.reporting.plotting"):
        importlib.import_module(module)
    return os.getpid()


def warm_up(workers: int | None = None) -> None:
    """Start the workers now, without waiting for them. Call it as early as possible in a script that is going to draw
    charts: the workers' imports then overlap with this process's own start-up instead of adding to it."""
    n = workers if workers is not None else default_workers()
    if n <= 1:
        return
    try:
        pool = _get_pool(n)
        for _ in range(n):
            pool.submit(_warm)  # one per worker: makes the executor start all n processes
    except (OSError, MemoryError, RuntimeError):
        _shutdown_pool()


def _call(task: Task) -> Any:
    return getattr(importlib.import_module(task.module), task.func)(*task.args, **task.kwargs)


def _worker(task: Task) -> tuple[str, Any, str | None]:
    """Runs in a pool process: (printed text, return value, formatted error or None)."""
    import core.reporting.winlong  # noqa: F401 -- long-path-safe savefig/to_csv, same as the parent has
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            value = _call(task)
        return buf.getvalue(), value, None
    except BaseException as exc:  # reported to the parent, which raises after everything else is drawn
        return buf.getvalue(), None, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"


def _run_sequential(plans: list[Plan]) -> None:
    for plan in plans:
        values = [_call(t) for t in plan.tasks]
        if plan.finish:
            plan.finish(values)


def run_plans(plans: list[Plan], workers: int | None = None) -> None:
    flat = [t for p in plans for t in p.tasks]
    n = min(workers if workers is not None else default_workers(), len(flat))
    if n <= 1:
        _run_sequential(plans)
        return
    try:
        outs = list(_get_pool(n).map(_worker, flat))
    except (BrokenProcessPool, OSError, MemoryError) as exc:
        _shutdown_pool()
        print(f"Parallel chart drawing unavailable ({type(exc).__name__}: {exc}) -- drawing one at a time.", flush=True)
        _run_sequential(plans)
        return

    i = 0
    failure: tuple[Task, str] | None = None
    for plan in plans:
        values = []
        for task in plan.tasks:
            text, value, error = outs[i]
            i += 1
            sys.stdout.write(text)
            values.append(value)
            if error and failure is None:
                failure = (task, error)
        if failure is None and plan.finish:
            plan.finish(values)
    sys.stdout.flush()
    if failure is not None:
        raise RuntimeError(f"chart {failure[0].name} failed:\n{failure[1]}")
