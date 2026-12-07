// CLI runner: the C++ equivalent of the old engine's backtest.py.
//
// If config.json's walk_forward.enabled is true (the shipped default), runs
// an in-sample (train) backtest and an out-of-sample (test) backtest, split
// by core::pipelines::compute_date_split — same as Python's
// run_standard_symbol() when compute_date_split() finds enough signal days
// to split. Otherwise (or if there aren't enough signal days to split) runs
// one full-history backtest, matching the "walk-forward disabled" branch.
//
// Output path matches Python's run_standard_symbol() layout, nested under the
// strategy name so different strategies' results never mix (config.json's
// "strategy_name", core::config::get_strategy_name()):
// {output_root}/{strategy_name}/standard/{symbol}/backtest/        (walk-forward disabled)
// {output_root}/{strategy_name}/standard/{symbol}/in_sample/        (walk-forward enabled)
// {output_root}/{strategy_name}/standard/{symbol}/out_of_sample/
//
// After each CSV write, automatically shells out to
// core/reporting/generate_charts.py for that phase (core::reporting::generate_charts)
// -- charts are not a separate manual step. Monte Carlo analysis
// (scripts/11_single_symbol_monte_carlo.py) stays a separate, user-run script.
#include <filesystem>
#include <iostream>
#include <string>

#include "core/config/config_loader.h"
#include "core/config/run_identity.h"
#include "core/pipelines/date_split.h"
#include "core/reporting/chart_trigger.h"
#include "core/platform/money_format.h"
#include "core/reporting/trade_csv_writer.h"
#include "core/simulation/engine.h"
#include "core/platform/cli_args.h"
#include "core/platform/console.h"
#include "core/execution/iceberg_orders.h"
#include "core/strategy/active_strategy.h"
#include "core/strategy/coin_flip.h"

namespace {

void print_metrics(const std::string& label, const core::simulation::BacktestMetrics& m) {
    std::cout << "\n=== " << label << " ===\n";
    std::cout << "Total trades:   " << m.total_trades << "\n";
    std::cout << "Win rate:       " << (m.win_rate * 100.0) << "%\n";
    std::cout << "Profit factor:  " << m.core.profit_factor << "\n";
    std::cout << "Total return:   " << (m.core.total_return * 100.0) << "%\n";
    std::cout << "Sharpe ratio:   " << m.core.sharpe_ratio << "\n";
    std::cout << "Final capital:  " << core::platform::money(m.final_capital) << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    core::platform::enable_utf8_console();
    core::reporting::set_charts_enabled(!core::platform::has_no_charts_flag(argc, argv));
    const std::string symbol_arg = core::platform::first_positional_arg(argc, argv);
    if (symbol_arg.empty()) {
        std::cerr << "Usage: 10_single_symbol_backtest_cli <SYMBOL> [--no-charts]\n";
        return 1;
    }
    const std::string& symbol = symbol_arg;

    const auto& strat_cfg = core::strategy::symbol_trading_cfg(symbol);
    const auto iceberg_settings = core::execution::get_iceberg_settings(core::config::get_trading_params(), core::config::get_iceberg_params(), &strat_cfg);

    const auto paths = core::config::get_paths();
    // Also handed to the chart step so a coin-flip / iceberg run's charts land beside ITS trades.csv.
    const std::string tree = "standard" + core::strategy::coin_flip::mode_suffix() +
                             core::execution::iceberg_mode_suffix(iceberg_settings);
    const std::filesystem::path root = std::filesystem::path(paths.output_root) / core::config::get_run_folder_name() /
                                        tree / symbol;

    const auto& wf = core::config::get_walk_forward_params();
    const auto split = wf.value("enabled", false) ? core::pipelines::compute_date_split(symbol) : std::nullopt;

    if (split.has_value()) {
        std::cout << "In-sample (train " << split->train_days << "/" << split->total_days << " days)\n";

        core::simulation::BacktestOptions is_options;
        is_options.tick_start_date = split->train_start;
        is_options.tick_end_date = split->train_end;
        const auto is_result = core::simulation::run_backtest(symbol, is_options);
        if (!is_result.trades.empty()) {
            print_metrics("In-Sample Backtest: " + symbol, is_result.metrics);
            core::reporting::write_backtest_csv(is_result, root / "in_sample");
            std::cout << "In-sample results: " << (root / "in_sample").string() << "\n";
            core::reporting::generate_charts(symbol, "in_sample", tree);
        } else {
            std::cout << "No trades executed for " << symbol << " (in-sample).\n";
        }

        std::cout << "\nOut-of-sample (test " << split->test_days << "/" << split->total_days << " days)\n";

        core::simulation::BacktestOptions oos_options;
        oos_options.tick_start_date = split->test_start;
        oos_options.tick_end_date = split->test_end;
        const auto oos_result = core::simulation::run_backtest(symbol, oos_options);
        if (!oos_result.trades.empty()) {
            print_metrics("Out-of-Sample: " + symbol, oos_result.metrics);
            core::reporting::write_backtest_csv_out_of_sample(oos_result, symbol, split->test_start, split->test_end,
                                                                root / "out_of_sample");
            std::cout << "Out-of-sample results: " << (root / "out_of_sample").string() << "\n";
            core::reporting::generate_charts(symbol, "out_of_sample", tree);
        } else {
            std::cout << "No trades executed in the out-of-sample period.\n";
        }

        std::cout << "\nStandard validation complete: " << root.string() << "\n";
        return 0;
    }

    std::cout << "Walk-forward disabled (or too few signal days to split) -- using full signal history.\n";
    core::simulation::BacktestOptions options;  // every field resolved from config.json, verbose=true
    const auto result = core::simulation::run_backtest(symbol, options);

    if (result.trades.empty()) {
        std::cout << "No trades executed for " << symbol << " -- nothing to write.\n";
        return 0;
    }

    const auto out_dir = root / "backtest";
    core::reporting::write_backtest_csv(result, out_dir);
    std::cout << "\nWrote " << result.trades.size() << " trades to " << (out_dir / "trades.csv").string() << "\n";
    std::cout << "Wrote summary to " << (out_dir / "summary.csv").string() << "\n";
    core::reporting::generate_charts(symbol, "backtest", tree);
    return 0;
}
