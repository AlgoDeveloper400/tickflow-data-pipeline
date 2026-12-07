// Orchestrates the full "standard" analysis pipeline for one strategy in
// dependency order: multi (portfolio) backtest -> rolling validation ->
// portfolio Monte Carlo -> coin-flip baseline comparison -> iceberg vs
// normal comparison -> take profit on/off comparison -> FTMO stages/payouts. Exists so scripts/
// 01_full_pipeline_cli.cpp doesn't have to be invoked script-by-script by
// hand, and so the two comparisons that each need a SECOND run with a
// config.json toggle flipped (coin-flip, iceberg) get that second run
// automatically instead of requiring the user to edit config.json and
// re-run things themselves. FTMO additionally runs a second time against
// the iceberg-mode backtest (alongside the baseline pass, not instead of
// it) once step 5 has produced that tree -- see 08_ftmo_stages_and_payouts.py.
// Deliberately excludes the sizing-sweep tools (13_sizing_sweep_cli /
// 14_multi_sizing_sweep_cli) -- external to this pipeline.
//
// Runs against ONE broker profile: whatever config.json's paths.broker names
// (the broker only selects the contract specs). There is no multi-broker comparison mode.
#pragma once

#include <string>
#include <vector>

namespace core::pipelines {

// Every strategy registered on disk (every strategies/<name>/ folder that
// has its own config.json), alphabetical. Shared by scripts/
// 01_full_pipeline_cli.cpp (usage/help listing) and
// run_full_pipeline_all_strategies() below, so the two never drift.
std::vector<std::string> discover_strategy_names();

// strategy_name must match an existing strategies/<name>/ folder. Sets
// config.json's top-level "strategy_name" to this value (same effect as
// hand-editing it, and left in place afterward) and runs every step in
// order. charts_enabled forwards --no-charts to the two CLI executables the
// same way every other CLI in this repo supports it.
//
// Returns false only when the strategy is unrecognized or the baseline multi
// backtest itself fails. Every other step is best-effort
// (logged, pipeline continues) since each one's own script/exe already
// degrades gracefully when its inputs are missing.
//
// take_profit_comparison (default on) adds the step that answers "does this strategy's take profit
// actually help?": after the baseline run it backtests the SAME signals once more with enable_take_profit
// flipped (the strategy's own config switch, restored afterwards) into a separate "Take Profit Test Runs"
// results tree -- never mixed with the real results -- and writes the comparison charts into this
// strategy's own results folder (<run folder>/Take Profit Comparison/). Costs about one extra backtest per
// strategy; pass false (CLI: --no-take-profit-comparison) to skip it.
//
// only_take_profit_comparison runs just the baseline backtest + that step (CLI: --take-profit-only), for a
// quick standalone take-profit test of one strategy.
bool run_full_pipeline(const std::string& strategy_name, bool charts_enabled = true,
                       bool take_profit_comparison = true, bool only_take_profit_comparison = false);

// Runs run_full_pipeline() for EVERY strategy found under strategies/<name>/
// (every folder with its own config.json), in alphabetical order, so the
// whole pipeline can run unattended across every registered strategy in one
// invocation instead of one at a time by hand. A failure on one strategy is
// logged and does NOT stop the batch -- every other strategy still gets its
// own full run, and the pass/fail outcome for each is summarized at the end.
// Each strategy runs in its OWN process (it launches 01_full_pipeline_cli.exe
// per strategy): the in-process steps cache a strategy's signal settings in
// statics, so reusing one process for several strategies silently ran the
// first strategy's signals under every later strategy's name (found
// 2026-10-22). run_full_pipeline() also refuses to run a second, different
// strategy in a process that already ran one.
// Leaves config.json's "strategy_name" set to whichever strategy ran last
// (the same side effect a single run_full_pipeline() call has).
//
// Returns true only if every strategy's pipeline succeeded.
bool run_full_pipeline_all_strategies(bool charts_enabled = true, bool take_profit_comparison = true);

}  // namespace core::pipelines
