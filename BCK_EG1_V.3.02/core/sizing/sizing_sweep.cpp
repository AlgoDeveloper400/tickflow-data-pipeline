#include "core/sizing/sizing_sweep.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>

#include "core/config/config_loader.h"
#include "core/data/data_loader.h"
#include "core/platform/parallel_jobs.h"
#include "core/simulation/engine.h"
#include "core/sizing/cell_metrics.h"
#include "core/strategy/active_strategy.h"

namespace core::sizing {

namespace {

// Every value on the increment-aligned lattice covering [lo, hi] is a valid
// candidate (a whole number of `increment` steps from lo) -- so picking
// `target_count` of THOSE lattice points, rather than linspace-ing [lo, hi]
// directly and snapping afterwards, guarantees the returned count is exact
// whenever the lattice has enough points to support it. Snap-then-dedup
// could silently collapse below target_count on a coarse increment: e.g.
// US2000's volume_step is 1.0 (whole lots only), so a lot_size range of
// 1.0-6.0 only has 6 valid values on the lattice -- asking for 10 distinct
// swept lot sizes there is not satisfiable, and this returns all 6 rather
// than pretending otherwise. Used for both lot_size (increment =
// SymbolSpecs::volume_step) and stoploss_points (increment =
// SymbolSpecs::trade_tick_size) -- both real specs-derived values, not
// arbitrary divisions of the range.
// lo + i*increment done in floating point accumulates representation noise
// (e.g. 1.7999999999999998 instead of 1.8) that's immaterial to simulation
// (differs from the true value by ~1e-16) but ugly in a CSV a person reads.
// Rounding to 6 decimal places is far finer than any real stoploss/lot value
// in this engine, so it only ever removes noise, never precision that matters.
double clean(double v) { return std::round(v * 1e6) / 1e6; }

std::vector<double> step_aligned_grid(double lo, double hi, double increment, int target_count) {
    if (increment <= 0.0 || hi <= lo || target_count <= 1) {
        return {lo};
    }
    // +1e-9: a range that's an exact multiple of `increment` should count
    // its endpoint (floating-point division can land just under the true
    // integer ratio).
    const long long n_valid = static_cast<long long>(std::floor((hi - lo) / increment + 1e-9)) + 1;
    if (n_valid <= 1) {
        return {lo};
    }
    if (n_valid <= target_count) {
        std::vector<double> out;
        out.reserve(static_cast<size_t>(n_valid));
        for (long long i = 0; i < n_valid; ++i) out.push_back(clean(lo + static_cast<double>(i) * increment));
        return out;
    }

    std::vector<double> out;
    out.reserve(static_cast<size_t>(target_count));
    std::set<long long> seen_idx;
    for (int i = 0; i < target_count; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(target_count - 1);
        const long long idx = std::llround(t * static_cast<double>(n_valid - 1));
        if (seen_idx.insert(idx).second) {
            out.push_back(clean(lo + static_cast<double>(idx) * increment));
        }
    }
    return out;
}

std::vector<double> lot_size_grid(const core::data::SymbolSpecs& specs, double base_lot_size,
                                   const SizingSweepConfig& cfg) {
    const double hi = std::min(specs.volume_max, base_lot_size * cfg.lot_multiplier_max);
    return step_aligned_grid(specs.volume_min, hi, specs.volume_step, std::max(1, cfg.lot_steps));
}

std::vector<double> stoploss_grid(const core::data::SymbolSpecs& specs, double base_stoploss_points,
                                   const SizingSweepConfig& cfg) {
    return step_aligned_grid(base_stoploss_points * cfg.stoploss_multiplier_min,
                              base_stoploss_points * cfg.stoploss_multiplier_max, specs.trade_tick_size,
                              std::max(1, cfg.stoploss_steps));
}

}  // namespace

SizingSweepConfig load_sizing_sweep_config() {
    const auto& j = core::config::get_sizing_sweep_params();
    SizingSweepConfig cfg;  // struct defaults double as the fallback when a key is absent
    cfg.stoploss_multiplier_min = j.value("stoploss_multiplier_min", cfg.stoploss_multiplier_min);
    cfg.stoploss_multiplier_max = j.value("stoploss_multiplier_max", cfg.stoploss_multiplier_max);
    cfg.stoploss_steps = j.value("stoploss_steps", cfg.stoploss_steps);
    cfg.lot_multiplier_max = j.value("lot_multiplier_max", cfg.lot_multiplier_max);
    cfg.lot_steps = j.value("lot_steps", cfg.lot_steps);
    cfg.cores = std::max(1, j.value("cores", cfg.cores));
    cfg.target_risk_min_usd = j.value("target_risk_min_usd", cfg.target_risk_min_usd);
    cfg.target_risk_max_usd = j.value("target_risk_max_usd", cfg.target_risk_max_usd);
    return cfg;
}

SizingSweepResult run_sizing_sweep(const std::string& symbol, const SizingSweepConfig& sweep_config, bool verbose) {
    const auto& cfg = core::strategy::symbol_trading_cfg(symbol);
    SizingSweepResult result;
    result.symbol = symbol;
    result.base_stoploss_points = cfg.value("stoploss_points", 0.0);
    result.base_lot_size = cfg.value("lot_size", 0.0);

    const auto& specs = core::data::load_symbol_specs(symbol);
    const auto stoplosses = stoploss_grid(specs, result.base_stoploss_points, sweep_config);
    const auto lots = lot_size_grid(specs, result.base_lot_size, sweep_config);

    std::vector<std::pair<double, double>> grid;
    grid.reserve(stoplosses.size() * lots.size());
    for (double sl : stoplosses) {
        for (double lot : lots) grid.push_back({sl, lot});
    }

    if (verbose) {
        std::cout << "\n" << std::string(60, '=') << "\nSizing sweep: " << symbol << "\n" << std::string(60, '=')
                   << "\n";
        std::cout << "Base config: stoploss_points=" << result.base_stoploss_points
                   << " lot_size=" << result.base_lot_size << "\n";
        std::cout << "Grid: " << stoplosses.size() << " stoploss values x " << lots.size() << " lot sizes = "
                   << grid.size() << " cells\n";
        if (static_cast<int>(stoplosses.size()) < sweep_config.stoploss_steps) {
            std::cout << "  Note: requested stoploss_steps=" << sweep_config.stoploss_steps
                       << " but only " << stoplosses.size()
                       << " distinct tick-aligned values exist in that range for " << symbol << ".\n";
        }
        if (static_cast<int>(lots.size()) < sweep_config.lot_steps) {
            std::cout << "  Note: requested lot_steps=" << sweep_config.lot_steps << " but only " << lots.size()
                       << " distinct volume_step-aligned lot sizes exist in that range for " << symbol
                       << " (volume_step=" << specs.volume_step << ").\n";
        }
    }

    const double initial_capital = core::config::get_trading_params().value("initial_capital", 10000.0);

    // Hardcoded, global -- not swept. Same value every cell in this sweep
    // uses, resolved once via the same merged per-symbol config lookup
    // signal_provider.cpp uses for the real backtest (symbol_trading_cfg),
    // so a future per-symbol override would be picked up correctly.
    const auto& strat_cfg = core::strategy::symbol_trading_cfg(symbol);
    const double take_profit_multiplier =
        strat_cfg.value("enable_take_profit", false) ? strat_cfg.value("take_profit_multiplier", 0.0) : 0.0;
    result.take_profit_multiplier = take_profit_multiplier;

    core::platform::prewarm_shared_caches({symbol});

    std::vector<SizingGridCell> cells(grid.size());
    core::platform::run_jobs_parallel(grid.size(), sweep_config.cores, [&](size_t i) {
        const auto [stoploss_points, lot_size] = grid[i];

        core::simulation::BacktestOptions options;
        options.verbose = false;
        options.max_drawdown_stop = 1.0;  // disabled: see plan's "Design decisions" #1 -- every cell
                                           // must be evaluated against full history for margin safety,
                                           // not halted early by an equity-drawdown stop.
        options.stoploss_points_override = stoploss_points;
        options.lot_size_override = lot_size;

        const auto backtest_result = core::simulation::run_backtest(symbol, options);

        SizingGridCell cell;
        cell.stoploss_points = stoploss_points;
        cell.lot_size = lot_size;
        cell.dollar_risk_per_trade = stoploss_points * lot_size * specs.point_value;

        const auto m = compute_cell_metrics(backtest_result, cell.dollar_risk_per_trade, take_profit_multiplier,
                                             initial_capital);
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
            core::platform::log_line("  stoploss=" + std::to_string(stoploss_points) + " lot=" +
                                      std::to_string(lot_size) + ": " + std::to_string(cell.total_trades) +
                                      " trades, " + std::to_string(cell.margin_call_count) + " margin calls, " +
                                      std::to_string(cell.insufficient_margin_count) + " insufficient-margin" +
                                      (cell.safe ? " [safe]\n" : " [UNSAFE]\n"));
        }
    });

    result.cells = std::move(cells);

    if (verbose) {
        const int safe_count = static_cast<int>(
            std::count_if(result.cells.begin(), result.cells.end(), [](const SizingGridCell& c) { return c.safe; }));
        std::cout << "\nSizing sweep complete for " << symbol << ": " << safe_count << "/" << result.cells.size()
                   << " cells safe.\n";
    }

    return result;
}

}  // namespace core::sizing
