#include "core/pipelines/multi_backtest_runner.h"

#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/config/config_loader.h"
#include "core/config/run_identity.h"
#include "core/pipelines/date_split.h"
#include "core/pipelines/run_context.h"
#include "core/reporting/chart_trigger.h"
#include "core/reporting/trade_csv_writer.h"
#include "core/simulation/engine.h"
#include "core/execution/iceberg_orders.h"
#include "core/strategy/active_strategy.h"
#include "core/strategy/coin_flip.h"

namespace core::pipelines {

bool run_multi_backtest_now() {
    const std::string label = "MULTI_BACKTEST";
    const auto symbols = forced_multi_asset_symbols();
    if (symbols.empty()) {
        std::cerr << "No multi_asset.symbols configured in config.json (after exclude_symbols).\n";
        return false;
    }

    // enable_iceberg is a per-strategy (occasionally per-symbol) setting, but no
    // shipped strategy varies it by symbol -- the first configured symbol's
    // merged trading config is representative for the whole portfolio run's
    // output-folder suffix. See core::execution::iceberg_mode_suffix's own doc
    // comment for why this can't just be a single global toggle like coin_flip's.
    const auto& strat_cfg = core::strategy::symbol_trading_cfg(symbols.front());
    const auto iceberg_settings = core::execution::get_iceberg_settings(core::config::get_trading_params(), core::config::get_iceberg_params(), &strat_cfg);

    const auto paths = core::config::get_paths();
    // "standard", "standard_coin_flip", "standard_iceberg" or both suffixes -- also handed to the
    // chart step so a coin-flip / iceberg run's charts land beside ITS trades.csv.
    const std::string tree = "standard" + core::strategy::coin_flip::mode_suffix() +
                             core::execution::iceberg_mode_suffix(iceberg_settings);
    const std::filesystem::path root = std::filesystem::path(paths.output_root) / core::config::get_run_folder_name() /
                                        tree / label;
    const auto& wf = core::config::get_walk_forward_params();
    const bool wf_enabled = wf.value("enabled", false);

    std::unordered_map<std::string, std::optional<core::pipelines::DateSplit>> splits;
    std::vector<core::simulation::PortfolioSymbolJob> jobs;
    bool any_split = false;
    for (const auto& sym : symbols) {
        const auto split = wf_enabled ? core::pipelines::compute_date_split(sym) : std::nullopt;
        splits[sym] = split;

        core::simulation::PortfolioSymbolJob job;
        job.symbol = sym;
        if (split.has_value()) {
            job.tick_start_date = split->train_start;
            job.tick_end_date = split->train_end;
            any_split = true;
        }
        jobs.push_back(job);
    }

    core::simulation::PortfolioBacktestOptions options;  // every field resolved from config.json, verbose=true
    const auto result = core::simulation::run_portfolio_backtest(jobs, options);

    const auto is_phase = any_split ? "in_sample" : "backtest";
    const auto is_dir = root / is_phase;
    if (!result.trades.empty()) {
        core::reporting::write_portfolio_backtest_csv(result, is_dir);
        std::cout << "\nWrote " << result.trades.size() << " trades to " << (is_dir / "trades.csv").string() << "\n";
        std::cout << "Wrote summary to " << (is_dir / "summary.csv").string() << "\n";
        core::reporting::generate_charts(label, is_phase, tree);
    } else {
        std::cout << "No trades executed for the portfolio (in-sample / full).\n";
    }

    if (!wf_enabled || !any_split) {
        std::cout << "\nStandard portfolio validation complete: " << root.string() << "\n";
        return true;
    }

    std::vector<core::simulation::PortfolioSymbolJob> oos_jobs;
    std::optional<std::chrono::year_month_day> test_start_min, test_end_max;
    for (const auto& sym : symbols) {
        const auto& split = splits.at(sym);
        if (!split.has_value()) continue;

        core::simulation::PortfolioSymbolJob job;
        job.symbol = sym;
        job.tick_start_date = split->test_start;
        job.tick_end_date = split->test_end;
        oos_jobs.push_back(job);

        if (!test_start_min.has_value() || split->test_start < *test_start_min) test_start_min = split->test_start;
        if (!test_end_max.has_value() || split->test_end > *test_end_max) test_end_max = split->test_end;
    }

    if (oos_jobs.empty()) {
        std::cout << "\nStandard portfolio validation complete: " << root.string() << "\n";
        return true;
    }

    const auto oos_result = core::simulation::run_portfolio_backtest(oos_jobs, options);
    const auto oos_dir = root / "out_of_sample";
    if (!oos_result.trades.empty()) {
        core::reporting::write_portfolio_backtest_csv_out_of_sample(oos_result, label, *test_start_min, *test_end_max,
                                                                       oos_dir);
        std::cout << "\nWrote " << oos_result.trades.size() << " out-of-sample trades to "
                   << (oos_dir / "trades_out_of_sample.csv").string() << "\n";
        std::cout << "Wrote summary to " << (oos_dir / "summary_out_of_sample.csv").string() << "\n";
        core::reporting::generate_charts(label, "out_of_sample", tree);
    } else {
        std::cout << "No trades executed in the out-of-sample period.\n";
    }

    std::cout << "\nStandard portfolio validation complete: " << root.string() << "\n";
    return true;
}

}  // namespace core::pipelines
