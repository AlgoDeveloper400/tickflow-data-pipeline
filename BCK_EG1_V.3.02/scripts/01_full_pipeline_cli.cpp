// CLI runner: the full standard-pipeline orchestrator. Runs every "standard"
// analysis this repo offers for ONE strategy, in the order later steps
// depend on: multi (portfolio) backtest -> rolling validation -> portfolio
// Monte Carlo -> coin-flip baseline comparison -> iceberg vs normal
// comparison -> take profit on/off comparison -> FTMO stages/payouts. See core/pipelines/full_pipeline.h/.cpp
// for the exact step list, why the order matters, and how the coin-flip/
// iceberg steps get their required SECOND run automatically.
//
// Usage:
//     01_full_pipeline_cli.exe <strategy_name> [--no-charts] [--no-take-profit-comparison | --take-profit-only]
//
// The take profit comparison (step 6/7) backtests the same signals once more with the strategy's
// enable_take_profit flipped and compares the two -- one extra backtest per strategy.
// --no-take-profit-comparison skips it; --take-profit-only runs just the baseline backtest + that step.
//
// <strategy_name> must match a strategies/<name>/ folder (e.g.
// sample_momentum). Sets config.json's top-level
// "strategy_name" to this value for the run (and leaves it set afterward --
// the same effect as hand-editing config.json to switch the active
// strategy). --no-charts is forwarded to the two backtest/rolling-validation
// executables, same flag every other CLI in this repo already supports.
//
// Runs against the broker profile named in config.json's paths.broker (it only selects the contract
// specs; the tick data is the same for every broker).
//
// Deliberately excludes the sizing-sweep tools (13_sizing_sweep_cli /
// 14_multi_sizing_sweep_cli); run those separately if needed.
//
// To run this for EVERY registered strategy in one go, see
// 02_full_pipeline_all_strategies_cli.exe instead.
#include <iostream>

#include "core/pipelines/full_pipeline.h"
#include "core/platform/cli_args.h"
#include "core/platform/console.h"

int main(int argc, char** argv) {
    core::platform::enable_utf8_console();
    core::platform::enable_unbuffered_stdout();

    const std::string strategy_name = core::platform::first_positional_arg(argc, argv);
    if (strategy_name.empty()) {
        std::cerr << "Usage: 01_full_pipeline_cli.exe <strategy_name> [--no-charts]\n"
                      "   (or 02_full_pipeline_all_strategies_cli.exe to run every strategy below)\n\n"
                      "Available strategies:\n";
        for (const auto& name : core::pipelines::discover_strategy_names()) {
            std::cerr << "  " << name << "\n";
        }
        return 1;
    }

    const bool charts_enabled = !core::platform::has_no_charts_flag(argc, argv);
    const bool take_profit_comparison = !core::platform::has_flag(argc, argv, "--no-take-profit-comparison");
    const bool only_take_profit = core::platform::has_flag(argc, argv, "--take-profit-only");
    return core::pipelines::run_full_pipeline(strategy_name, charts_enabled, take_profit_comparison, only_take_profit) ? 0 : 1;
}
