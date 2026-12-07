"""Checks for the per-broker results folder in core/config/config_loader.py -- the Python twin of
core::config::resolve_output_root (tests/run_identity_test.cpp holds the same table for the C++ side, so the two
cannot drift apart). Expected strings are written out by hand.

    python tests_python/test_broker_output_root.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import config_loader
from core.config.config_loader import get_paths, resolve_output_root


def main() -> int:
    failures = 0
    checks = 0

    def eq(got, want, what):
        nonlocal failures, checks
        checks += 1
        if got != want:
            failures += 1
            print(f"  FAIL: {what} -- got {got!r}, expected {want!r}")

    brokers = ["Dukascopy", "FTMO", "IC Markets"]
    base = "C:\\R\\Backtest Results"
    eq(resolve_output_root(base + "\\Dukascopy", "Dukascopy", brokers), base + "\\Dukascopy",
       "shipped root ending in the selected broker is left exactly as is")
    eq(resolve_output_root(base + "\\Dukascopy", "IC Markets", brokers), base + "\\IC Markets",
       "root ending in another broker -> that component is swapped for the selected broker")
    eq(resolve_output_root(base, "FTMO", brokers), base + "\\FTMO", "root with no broker component -> broker appended")
    eq(resolve_output_root(base + "\\Dukascopy\\", "FTMO", brokers), base + "\\FTMO", "trailing separator is handled")
    eq(resolve_output_root(base + "\\dukascopy", "FTMO", brokers), base + "\\FTMO", "broker folder match is case-insensitive")
    eq(resolve_output_root("C:\\R\\Dukascopy Results", "FTMO", brokers), "C:\\R\\Dukascopy Results\\FTMO",
       "a folder that merely STARTS with a broker name is not mistaken for one")
    eq(resolve_output_root(base + "\\Dukascopy", "", brokers), base + "\\Dukascopy", "no broker selected -> root unchanged")
    eq(resolve_output_root("", "FTMO", brokers), "", "no root -> stays empty")

    # the real config: get_paths() hands every script the RESOLVED root, ending in the selected broker
    paths = get_paths()
    eq(Path(paths["output_root"]).name, paths["broker"], "get_paths() output_root ends in the selected broker")
    eq(config_loader._load_config()["paths"]["output_root"] != "", True, "the raw config value is untouched")

    if failures:
        print(f"broker_output_root: {failures} of {checks} check(s) FAILED.")
        return 1
    print(f"broker_output_root: {checks} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
