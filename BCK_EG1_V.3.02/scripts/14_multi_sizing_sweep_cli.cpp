// CLI runner: runs core::sizing's stoploss/lot-size sweep independently for
// every symbol in config.json's multi_asset.symbols (minus exclude_symbols,
// same set core::pipelines::forced_multi_asset_symbols() resolves for the
// other portfolio CLIs).
//
// This is NOT a joint shared-margin sweep across symbols -- each symbol's
// grid is evaluated on its own account/margin, one after another, and
// written to its own output folder. A joint sweep would be combinatorially
// infeasible (N symbols x M combos each -> M^N if done jointly); see
// core/sizing/sizing_sweep.h's file header and the plan this was built from.
//
// Output path per symbol: {output_root}/{strategy_name}/sizing_optimization/{symbol}/stoploss_lot/
// and .../breakeven_trailing/ -- same layout 13_sizing_sweep_cli.cpp writes for
// a single symbol.
#include <iostream>
#include <string>

#include "core/pipelines/run_context.h"
#include "core/platform/cli_args.h"
#include "core/platform/console.h"
#include "core/reporting/chart_trigger.h"
#include "core/sizing/breakeven_trailing_sweep.h"
#include "core/sizing/sizing_output.h"
#include "core/sizing/sizing_sweep.h"

// argc/argv only for --no-charts; 14_multi_sizing_sweep_cli takes no positional arguments.
int main(int argc, char** argv) {
    core::platform::enable_utf8_console();
    core::reporting::set_charts_enabled(!core::platform::has_no_charts_flag(argc, argv));

    const auto symbols = core::pipelines::forced_multi_asset_symbols();
    if (symbols.empty()) {
        std::cerr << "No multi_asset.symbols configured in config.json (after exclude_symbols).\n";
        return 1;
    }

    const auto sweep_config = core::sizing::load_sizing_sweep_config();
    const auto bt_sweep_config = core::sizing::load_breakeven_trailing_sweep_config();

    for (const auto& symbol : symbols) {
        const auto result = core::sizing::run_sizing_sweep(symbol, sweep_config);

        const auto root = core::sizing::stoploss_lot_root(symbol);
        core::sizing::write_sweep_config(root, result, sweep_config);
        core::sizing::write_sweep_results_csv(root, result);

        std::cout << "\nSizing sweep results (" << symbol
                   << "): " << (root / "csv" / "sweep_results.csv").string() << "\n";

        core::reporting::generate_sizing_charts(root, symbol);

        const auto bt_result = core::sizing::run_breakeven_trailing_sweep(symbol, bt_sweep_config);

        const auto bt_root = core::sizing::breakeven_trailing_root(symbol);
        core::sizing::write_breakeven_trailing_sweep_config(bt_root, bt_result, bt_sweep_config);
        core::sizing::write_breakeven_trailing_results_csv(bt_root, bt_result);

        std::cout << "\nBreakeven/trailing sweep results (" << symbol
                   << "): " << (bt_root / "csv" / "sweep_results.csv").string() << "\n";

        core::reporting::generate_breakeven_trailing_charts(bt_root, symbol);
    }

    std::cout << "\nSizing sweep complete for " << symbols.size() << " symbols.\n";
    return 0;
}
