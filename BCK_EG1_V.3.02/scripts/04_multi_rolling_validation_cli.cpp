// CLI runner: the C++ equivalent of the old engine's
// rolling_validation_multi_symbol.py (see core/rolling/rolling_pipeline.h
// for scope). Symbols come
// from config.json's multi_asset.symbols minus exclude_symbols — same
// resolution as 03_multi_backtest_cli.exe (see core/pipelines/run_context.h).
#include <iostream>

#include "core/pipelines/run_context.h"
#include "core/rolling/rolling_pipeline.h"
#include "core/platform/cli_args.h"
#include "core/reporting/chart_trigger.h"
#include "core/platform/console.h"

// argc/argv only for --no-charts; 04_multi_rolling_validation_cli takes no positional arguments.
int main(int argc, char** argv) {
    core::platform::enable_utf8_console();
    core::reporting::set_charts_enabled(!core::platform::has_no_charts_flag(argc, argv));
    const auto symbols = core::pipelines::forced_multi_asset_symbols();
    if (symbols.empty()) {
        std::cerr << "No multi_asset.symbols configured in config.json (after exclude_symbols).\n";
        return 1;
    }
    core::rolling::run_rolling_validation_portfolio(symbols);
    return 0;
}
