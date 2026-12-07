"""Minimal Python config reader for this engine's Python-only pieces
(graphing, Monte Carlo analysis) — NOT a port of the Python engine's
core/config/config_loader.py. This engine's real config loading is C++
(config_loader.h/.cpp); the handful of fields the Python analysis scripts
need (paths.output_root, monte_carlo.n_sims/seed) are read directly from
config.json here instead of duplicating the full C++ module in Python.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

_CONFIG: dict | None = None


def _absolutize_paths(cfg: dict, project_root: Path) -> None:
    """Relative paths in config.json are resolved against the project root (twin of the C++ loader)."""
    def fix(section: dict, key: str) -> None:
        value = section.get(key)
        if isinstance(value, str) and value and not Path(value).is_absolute():
            section[key] = (project_root / value).resolve().as_posix()

    for key in ("tick_root", "specs_root", "output_root", "comparisons_root"):
        fix(cfg.get("paths", {}), key)
    fix(cfg.get("news", {}), "news_root")
    fix(cfg.get("holidays", {}), "holiday_root")


def _load_config() -> dict:
    global _CONFIG
    if _CONFIG is None:
        config_path = Path(__file__).resolve().parents[2] / "config.json"
        with open(config_path, encoding="utf-8") as f:
            _CONFIG = json.load(f)
        _absolutize_paths(_CONFIG, config_path.parent)
    return _CONFIG


def list_known_brokers(specs_root: str) -> list[str]:
    """Names of the broker folders under specs_root (specs_root/<broker>/<symbol>/specs.csv), sorted."""
    try:
        return sorted(p.name for p in Path(specs_root).iterdir() if p.is_dir())
    except OSError:
        return []


def resolve_output_root(configured: str, broker: str, known_brokers: list[str]) -> str:
    """Twin of core::config::resolve_output_root (config_loader.cpp): results go to <parent>/<broker>. If the
    configured output_root already ends in a known broker's folder name (the shipped ".../Backtest
    Results/Dukascopy") that last component is replaced by the selected broker, otherwise the broker is appended.
    Empty broker or empty root -> unchanged."""
    if not configured or not broker:
        return configured
    p = Path(configured)
    if p.name.lower() in {b.lower() for b in known_brokers}:
        p = p.parent
    return str(p / broker)


def get_paths() -> dict:
    """The "paths" section, with output_root already resolved for the selected broker (paths.broker) so every
    script reads and writes the same per-broker results folder the C++ engine uses."""
    paths = dict(_load_config()["paths"])
    broker = paths.get("broker", "")
    if broker and paths.get("output_root"):
        paths["output_root"] = resolve_output_root(paths["output_root"], broker, list_known_brokers(paths.get("specs_root", "")))
    return paths


def get_strategy_name() -> str:
    """Mirrors core::config::get_strategy_name() — every output path nests
    under {output_root}/{strategy_name}/... ."""
    return _load_config().get("strategy_name", "default_strategy")


def get_run_folder_name() -> str:
    """The results-folder name of the run Python is working on: <strategy>_<account>_<id>, decided by the C++
    engine (core/config/run_identity.cpp) from every setting + the signal files' content.

    1. env BCK_RUN_FOLDER -- set by the C++ process that started this script (the pipeline's Python steps), or
       by you in a terminal to point a script at one specific older run;
    2. else <output_root>/latest_run.json -- the most recent run of the active strategy (a script started by hand
       after a run: 06 / 07 / 08 / 09 ...);
    3. else the plain strategy name (nothing has been run yet)."""
    env = os.environ.get("BCK_RUN_FOLDER", "").strip()
    if env:
        return env
    strategy = get_strategy_name()
    try:
        with open(Path(get_paths()["output_root"]) / "latest_run.json", encoding="utf-8") as f:
            folder = json.load(f).get(strategy)
        if folder and (Path(get_paths()["output_root"]) / folder).is_dir():
            return folder
    except (OSError, ValueError, AttributeError):
        pass
    return strategy


def get_strategy_output_root() -> Path:
    """{output_root}/{run folder} -- where every result of the current run lives (standard/, rolling_validation/,
    the comparison and analysis folders...). Replaces the old {output_root}/{strategy_name}."""
    return Path(get_paths()["output_root"]) / get_run_folder_name()


def get_trading_params() -> dict:
    """Only initial_capital is read here (by rolling_metrics) — the C++ side
    owns every other trading parameter."""
    return _load_config().get("trading", {})


def get_monte_carlo_params() -> dict:
    return _load_config().get("monte_carlo", {})


def get_monte_carlo_n_sims() -> int:
    raw = get_monte_carlo_params().get("n_sims", 2000)
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 2000


def get_monte_carlo_seed() -> int | None:
    raw = get_monte_carlo_params().get("seed")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def get_coin_flip_baseline_params() -> dict:
    return _load_config().get("coin_flip_baseline", {})


def get_ftmo_params() -> dict:
    return _load_config().get("ftmo", {})
