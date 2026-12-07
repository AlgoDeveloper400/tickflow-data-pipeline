// CLI runner: runs the full standard pipeline (see 01_full_pipeline_cli.exe /
// core/pipelines/full_pipeline.h) for EVERY strategy registered under
// strategies/<name>/, one after another, so the whole thing is fully
// automatable across the strategy set instead of invoking 01_full_pipeline_cli
// once per strategy by hand. Each strategy gets its own complete run: multi
// backtest -> rolling validation -> portfolio Monte Carlo -> coin-flip
// comparison -> iceberg comparison (+ its FTMO pass) -> take profit comparison -> FTMO stages/payouts.
//
// A failure on one strategy is logged and does NOT stop the batch -- every
// remaining strategy still gets its own full run, and a pass/fail summary
// prints at the end. Exit code is 0 only if every strategy succeeded.
//
// Usage:
//     02_full_pipeline_all_strategies_cli.exe [--no-charts] [--no-take-profit-comparison]
//
// Every strategy's run includes the take profit on/off comparison (step 6/7 of 01_full_pipeline_cli);
// --no-take-profit-comparison skips it for all of them.
//
// Runs against the broker profile named in config.json's paths.broker
// (Dukascopy). The multi-broker comparison (--broker) was removed 2026-10-22.
//
// Leaves config.json's "strategy_name" set to whichever strategy ran last
// (the same side effect running 01_full_pipeline_cli.exe by hand would have).
#include <iostream>

#include "core/pipelines/full_pipeline.h"
#include "core/platform/cli_args.h"
#include "core/platform/console.h"

int main(int argc, char** argv) {
    core::platform::enable_utf8_console();
    core::platform::enable_unbuffered_stdout();

    const bool charts_enabled = !core::platform::has_no_charts_flag(argc, argv);
    const bool take_profit_comparison = !core::platform::has_flag(argc, argv, "--no-take-profit-comparison");
    return core::pipelines::run_full_pipeline_all_strategies(charts_enabled, take_profit_comparison) ? 0 : 1;
}
