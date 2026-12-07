// CLI runner: grid-searches stoploss_points x lot_size for one symbol and
// reports which combinations stay safe under the account's real margin/
// leverage rules over the symbol's full signal history. Not a profit search
// -- see core/sizing/sizing_sweep.h for what "safe" means and why.
//
// Sweep ranges are relative to the symbol's own current
// strategies/<strategy_name>/config.json stoploss_points/lot_size,
// via config.json's "sizing_sweep" section (core::sizing::load_sizing_sweep_config()).
//
// Output path: {output_root}/{strategy_name}/sizing_optimization/{symbol}/stoploss_lot/ --
// sweep_config.json, csv/sweep_results.csv, charts/ (unless --no-charts).
// Runs a second, paired sweep right after (breakeven_multiplier x
// trailing_multiplier, held at this sweep's base stoploss/lot) into the
// sibling folder {output_root}/{strategy_name}/sizing_optimization/{symbol}/breakeven_trailing/
// -- see core/sizing/breakeven_trailing_sweep.h.
#include <iostream>
#include <string>

#include "core/platform/cli_args.h"
#include "core/platform/console.h"
#include "core/reporting/chart_trigger.h"
#include "core/sizing/breakeven_trailing_sweep.h"
#include "core/sizing/sizing_output.h"
#include "core/sizing/sizing_sweep.h"

int main(int argc, char** argv) {
    core::platform::enable_utf8_console();
    core::reporting::set_charts_enabled(!core::platform::has_no_charts_flag(argc, argv));

    const std::string symbol = core::platform::first_positional_arg(argc, argv);
    if (symbol.empty()) {
        std::cerr << "Usage: 13_sizing_sweep_cli <SYMBOL> [--no-charts]\n";
        return 1;
    }

    const auto sweep_config = core::sizing::load_sizing_sweep_config();
    const auto result = core::sizing::run_sizing_sweep(symbol, sweep_config);

    const auto root = core::sizing::stoploss_lot_root(symbol);
    core::sizing::write_sweep_config(root, result, sweep_config);
    core::sizing::write_sweep_results_csv(root, result);

    std::cout << "\nSizing sweep results: " << (root / "csv" / "sweep_results.csv").string() << "\n";

    core::reporting::generate_sizing_charts(root, symbol);

    // Paired second sweep, same symbol: breakeven_multiplier x
    // trailing_multiplier, held at the stoploss/lot values just swept above
    // (see core/sizing/breakeven_trailing_sweep.h for why this is a separate
    // grid rather than a 4-way cross product).
    const auto bt_sweep_config = core::sizing::load_breakeven_trailing_sweep_config();
    const auto bt_result = core::sizing::run_breakeven_trailing_sweep(symbol, bt_sweep_config);

    const auto bt_root = core::sizing::breakeven_trailing_root(symbol);
    core::sizing::write_breakeven_trailing_sweep_config(bt_root, bt_result, bt_sweep_config);
    core::sizing::write_breakeven_trailing_results_csv(bt_root, bt_result);

    std::cout << "\nBreakeven/trailing sweep results: " << (bt_root / "csv" / "sweep_results.csv").string() << "\n";

    core::reporting::generate_breakeven_trailing_charts(bt_root, symbol);

    return 0;
}
