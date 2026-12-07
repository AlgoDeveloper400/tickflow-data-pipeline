"""Take-profit test: does having a take profit make more money than not having one?

For every strategy (or the ones you name) this backtests the SAME signals twice with the real engine -- once
with the strategy's take profit ON, once OFF (strategies/<name>/config.json "enable_take_profit"; nothing else
changes) -- then compares the two and prints a plain answer.

    python scripts/15_take_profit_comparison.py                      # every registered strategy
    python scripts/15_take_profit_comparison.py sample_momentum sample_mean_reversion
    python scripts/15_take_profit_comparison.py --compare-only       # compare runs already done, run nothing
    python scripts/15_take_profit_comparison.py --charts             # also draw the engine's usual charts in each run (slower)

The C++ pipelines (01_full_pipeline_cli / 02_full_pipeline_all_strategies_cli) now run this comparison as
their step 6/7, so for normal use you do not need this script at all. It calls it with
    python scripts/15_take_profit_comparison.py --pipeline <strategy>
which compares that pipeline run's own baseline results with the take-profit-flipped run it just made.

It runs the portfolio backtest (in-sample AND out-of-sample, per config.json's walk_forward split) with your
current config.json settings (broker, account size, lot scaling...). The test runs are written to
"Backtest Results/Take Profit Test Runs/<broker>/", never into your real results. While it runs it edits
config.json (strategy_name, output_root) and each strategy's enable_take_profit; every file is put back exactly
as it was when it finishes -- or on the next start, if it was interrupted. Do not run another backtest at the
same time.

Results, inside each strategy's own results folder (its most recent run):
    {output_root}/<strategy>_<account>_<id>/Take Profit Comparison/
        <phase>_tp_vs_no_tp.png, <phase>_paired_trades.csv, verdict.md
plus one cross-strategy summary: {comparisons_root}/Take Profit Comparison/summary/
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.reporting.winlong  # noqa: F401 -- patches savefig/to_csv for Windows long paths on import
from core.comparison import take_profit_comparison as tpc


def run_pipeline_mode(strategy: str) -> int:
    """Called by the C++ pipeline's take profit step (config.json already restored by then)."""
    from core.config.config_loader import get_paths

    _, test_results = tpc.test_roots()
    try:
        spec = tpc.pipeline_pair(strategy, Path(get_paths()["output_root"]), test_results)
    except ValueError as exc:
        print(f"Take profit comparison skipped for {strategy}: {exc}", file=sys.stderr)
        return 1
    table = tpc.compare_pairs({strategy: spec})
    tpc.print_verdict(table)
    return 0


def main() -> int:
    args = sys.argv[1:]
    if "--pipeline" in args:
        i = args.index("--pipeline")
        if i + 1 >= len(args):
            raise SystemExit("--pipeline needs a strategy name")
        return run_pipeline_mode(args[i + 1])

    compare_only = "--compare-only" in args
    charts = "--charts" in args
    names = [a for a in args if not a.startswith("--")]

    known = tpc.registered_strategies()
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(f"Unknown strategy: {', '.join(unknown)}\nRegistered: {', '.join(known)}")
    strategies = names or known

    if compare_only:
        tpc.restore_if_interrupted()
        _, results_root = tpc.test_roots()
        folders = {}
        for s in strategies:
            pair = tpc.find_latest_pair(s, results_root)
            if pair is None:
                print(f"  {s}: no matching take-profit ON + OFF runs under {results_root} -- skipped")
            else:
                folders[s] = pair
        if not folders:
            raise SystemExit("Nothing to compare. Run without --compare-only first.")
    else:
        print(f"Take profit test: {len(strategies)} strateg{'y' if len(strategies) == 1 else 'ies'} x (ON, OFF) = "
              f"{2 * len(strategies)} backtests. Your configs are restored afterwards.\n", flush=True)
        folders, results_root = tpc.run_all(strategies, show_charts=charts)

    from core.config.config_loader import get_paths

    table = tpc.compare_pairs(tpc.pairs_from_folders(folders, results_root, Path(get_paths()["output_root"])))
    tpc.print_verdict(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
