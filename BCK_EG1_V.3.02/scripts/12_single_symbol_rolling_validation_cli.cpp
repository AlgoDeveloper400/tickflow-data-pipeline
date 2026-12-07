// CLI runner: the C++ equivalent of the old engine's rolling_validation.py
// (single-symbol; see core/rolling/rolling_pipeline.h for scope).
#include <iostream>
#include <string>

#include "core/rolling/rolling_pipeline.h"
#include "core/platform/cli_args.h"
#include "core/platform/console.h"
#include "core/reporting/chart_trigger.h"

int main(int argc, char** argv) {
    core::platform::enable_utf8_console();
    core::reporting::set_charts_enabled(!core::platform::has_no_charts_flag(argc, argv));
    const std::string symbol_arg = core::platform::first_positional_arg(argc, argv);
    if (symbol_arg.empty()) {
        std::cerr << "Usage: 12_single_symbol_rolling_validation_cli <SYMBOL> [--no-charts]\n";
        return 1;
    }
    core::rolling::run_rolling_validation_symbol(symbol_arg);
    return 0;
}
