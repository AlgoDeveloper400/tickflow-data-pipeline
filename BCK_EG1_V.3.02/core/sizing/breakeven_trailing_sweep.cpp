#include "core/sizing/breakeven_trailing_sweep.h"

#include <algorithm>
#include <cmath>
#include <iostream>

#include "core/config/config_loader.h"
#include "core/data/data_loader.h"
#include "core/platform/parallel_jobs.h"
#include "core/simulation/engine.h"
#include "core/sizing/cell_metrics.h"
#include "core/strategy/active_strategy.h"

namespace core::sizing {

namespace {

double clean(double v) { return std::round(v * 1e6) / 1e6; }

// `steps` evenly-spaced points across [base_value * mult_min, base_value *
// mult_max], PLUS 0.0 (fully disabled) always included as an extra point --
// see breakeven_trailing_sweep.h for why 0 matters here (it's the currently
// shipped, live configuration, not just an edge case). base_value is the raw
// config number (e.g. 2.0) regardless of whether the enable_ flag is
// currently on -- the user's instruction was to anchor ranges to the
// hardcoded NUMBER, independent of whether it happens to be switched on today.
std::vector<double> multiplier_grid(double base_value, double mult_min, double mult_max, int steps) {
    std::vector<double> out = {0.0};
    if (base_value <= 0.0 || steps <= 0) return out;
    if (steps == 1) {
        out.push_back(clean(base_value * mult_min));
        return out;
    }
    for (int i = 0; i < steps; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(steps - 1);
        out.push_back(clean(base_value * (mult_min + t * (mult_max - mult_min))));
    }
    return out;
}

}  // namespace

BreakevenTrailingSweepConfig load_breakeven_trailing_sweep_config() {
    const auto& j = core::config::get_sizing_sweep_params();
    BreakevenTrailingSweepConfig cfg;  // struct defaults double as the fallback
    cfg.breakeven_multiplier_min = j.value("breakeven_multiplier_min", cfg.breakeven_multiplier_min);
    cfg.breakeven_multiplier_max = j.value("breakeven_multiplier_max", cfg.breakeven_multiplier_max);
    cfg.breakeven_steps = j.value("breakeven_steps", cfg.breakeven_steps);
    cfg.trailing_multiplier_min = j.value("trailing_multiplier_min", cfg.trailing_multiplier_min);
    cfg.trailing_multiplier_max = j.value("trailing_multiplier_max", cfg.trailing_multiplier_max);
    cfg.trailing_steps = j.value("trailing_steps", cfg.trailing_steps);
    cfg.cores = std::max(1, j.value("cores", cfg.cores));
    cfg.target_risk_min_usd = j.value("target_risk_min_usd", cfg.target_risk_min_usd);
    cfg.target_risk_max_usd = j.value("target_risk_max_usd", cfg.target_risk_max_usd);
    return cfg;
}

BreakevenTrailingSweepResult run_breakeven_trailing_sweep(const std::string& symbol,
                                                            const BreakevenTrailingSweepConfig& sweep_config,
                                                            bool verbose) {
    const auto& cfg = core::strategy::symbol_trading_cfg(symbol);
    BreakevenTrailingSweepResult result;
    result.symbol = symbol;
    result.stoploss_points = cfg.value("stoploss_points", 0.0);
    result.lot_size = cfg.value("lot_size", 0.0);

    // Raw config numbers, independent of the enable_ flags -- these anchor
    // the sweep range. base_breakeven_multiplier/base_trailing_multiplier on
    // the result instead reflect the truly-live state (0 if disabled) for
    // reference in sweep_config.json.
    const double raw_breakeven_multiplier = cfg.value("breakeven_multiplier", 2.0);
    const double raw_trailing_multiplier = cfg.value("trailing_stop_multiplier", 1.0);
    result.base_breakeven_multiplier = cfg.value("enable_breakeven", false) ? raw_breakeven_multiplier : 0.0;
    result.base_trailing_multiplier = cfg.value("enable_trailing_stop", false) ? raw_trailing_multiplier : 0.0;
    result.take_profit_multiplier =
        cfg.value("enable_take_profit", false) ? cfg.value("take_profit_multiplier", 0.0) : 0.0;

    const auto& specs = core::data::load_symbol_specs(symbol);
    result.dollar_risk_per_trade = result.stoploss_points * result.lot_size * specs.point_value;

    const auto breakevens = multiplier_grid(raw_breakeven_multiplier, sweep_config.breakeven_multiplier_min,
                                             sweep_config.breakeven_multiplier_max, sweep_config.breakeven_steps);
    const auto trailings = multiplier_grid(raw_trailing_multiplier, sweep_config.trailing_multiplier_min,
                                            sweep_config.trailing_multiplier_max, sweep_config.trailing_steps);

    std::vector<std::pair<double, double>> grid;
    grid.reserve(breakevens.size() * trailings.size());
    for (double be : breakevens) {
        for (double tr : trailings) grid.push_back({be, tr});
    }

    if (verbose) {
        std::cout << "\n" << std::string(60, '=') << "\nBreakeven/trailing sweep: " << symbol << "\n"
                   << std::string(60, '=') << "\n";
        std::cout << "Fixed at base config: stoploss_points=" << result.stoploss_points
                   << " lot_size=" << result.lot_size << " ($" << result.dollar_risk_per_trade
                   << " risk/trade)\n";
        std::cout << "Grid: " << breakevens.size() << " breakeven values (incl. disabled) x " << trailings.size()
                   << " trailing values (incl. disabled) = " << grid.size() << " cells\n";
    }

    const double initial_capital = core::config::get_trading_params().value("initial_capital", 10000.0);

    core::platform::prewarm_shared_caches({symbol});

    std::vector<BreakevenTrailingGridCell> cells(grid.size());
    core::platform::run_jobs_parallel(grid.size(), sweep_config.cores, [&](size_t i) {
        const auto [breakeven_multiplier, trailing_multiplier] = grid[i];

        core::simulation::BacktestOptions options;
        options.verbose = false;
        options.max_drawdown_stop = 1.0;  // disabled, same reasoning as sizing_sweep.cpp: every
                                           // cell must run the full history for margin safety.
        options.stoploss_points_override = result.stoploss_points;
        options.lot_size_override = result.lot_size;
        options.breakeven_multiplier_override = breakeven_multiplier;
        options.trailing_stop_multiplier_override = trailing_multiplier;

        const auto backtest_result = core::simulation::run_backtest(symbol, options);

        BreakevenTrailingGridCell cell;
        cell.breakeven_multiplier = breakeven_multiplier;
        cell.trailing_multiplier = trailing_multiplier;

        const auto m = compute_cell_metrics(backtest_result, result.dollar_risk_per_trade,
                                             result.take_profit_multiplier, initial_capital);
        cell.total_trades = m.total_trades;
        cell.margin_call_count = m.margin_call_count;
        cell.insufficient_margin_count = m.insufficient_margin_count;
        cell.first_margin_call_date = m.first_margin_call_date;
        cell.final_capital = m.final_capital;
        cell.max_drawdown_pct = m.max_drawdown_pct;
        cell.safe = m.safe;
        cell.avg_commission_usd = m.avg_commission_usd;
        cell.avg_slippage_usd = m.avg_slippage_usd;
        cell.cost_pct_of_risk = m.cost_pct_of_risk;
        cell.dollar_reward_per_trade = m.dollar_reward_per_trade;
        cell.take_profit_hit_count = m.take_profit_hit_count;
        cell.take_profit_hit_rate = m.take_profit_hit_rate;

        cells[i] = cell;

        if (verbose) {
            core::platform::log_line("  breakeven=" + std::to_string(breakeven_multiplier) + " trailing=" +
                                      std::to_string(trailing_multiplier) + ": " + std::to_string(cell.total_trades) +
                                      " trades, " + std::to_string(cell.margin_call_count) + " margin calls, " +
                                      std::to_string(cell.insufficient_margin_count) + " insufficient-margin" +
                                      (cell.safe ? " [safe]\n" : " [UNSAFE]\n"));
        }
    });

    result.cells = std::move(cells);

    if (verbose) {
        const int safe_count = static_cast<int>(std::count_if(
            result.cells.begin(), result.cells.end(), [](const BreakevenTrailingGridCell& c) { return c.safe; }));
        std::cout << "\nBreakeven/trailing sweep complete for " << symbol << ": " << safe_count << "/"
                   << result.cells.size() << " cells safe.\n";
    }

    return result;
}

}  // namespace core::sizing
