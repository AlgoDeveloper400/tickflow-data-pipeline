// Stoploss / lot-size sizing sweep: for one symbol, grid-search
// stoploss_points x lot_size and report which combinations stay safe under
// the account's real margin/leverage rules over the symbol's full signal
// history. NOT a profit search — margin_call_count is the safety signal
// this module cares about; final_capital/max_drawdown_pct are reported for
// context only.
//
// Reuses core::simulation::run_backtest() unmodified (via its new
// stoploss_points_override/lot_size_override) so every grid cell goes
// through the exact same margin enforcement as a real backtest
// (core/simulation/simulator.cpp's margin-call check) — this module adds no
// new margin logic.
#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <vector>

namespace core::sizing {

// From config.json's "sizing_sweep" section (see get_sizing_sweep_config()
// in config_loader.h). Ranges are RELATIVE to the symbol's own current
// stoploss_points/lot_size in strategies/<strategy_name>/config.json.
struct SizingSweepConfig {
    double stoploss_multiplier_min = 0.3;
    double stoploss_multiplier_max = 3.0;
    int stoploss_steps = 10;
    double lot_multiplier_max = 3.0;
    int lot_steps = 10;
    int cores = 1;

    // The user's intended per-trade $ risk band (dollar_risk_per_trade =
    // stoploss_points * lot_size * point_value). Purely for chart annotation
    // -- highlights which grid cells land in this band -- does not affect
    // which cells get run.
    double target_risk_min_usd = 35.0;
    double target_risk_max_usd = 50.0;
};

// Reads config.json's "sizing_sweep" section (core::config::get_sizing_sweep_params())
// into a typed SizingSweepConfig, falling back to this struct's defaults for
// any field the section omits or the file lacks entirely — same graceful
// pattern as core::config::get_rolling_validation_cores().
SizingSweepConfig load_sizing_sweep_config();

struct SizingGridCell {
    double stoploss_points = 0.0;
    double lot_size = 0.0;  // requested; simulator.cpp auto-derates via
                             // scale_lots_to_available_margin if this doesn't
                             // fit available margin at entry -- see
                             // insufficient_margin_count below for when that
                             // derating fails entirely (couldn't even open the
                             // broker minimum).
    int total_trades = 0;
    int margin_call_count = 0;         // requested size opened, then got force-closed
                                        // by adverse price movement (simulator.cpp's
                                        // margin_stop_pct check, exit reason "Margin call")
    int insufficient_margin_count = 0;  // requested size couldn't even open the
                                         // broker minimum against available margin
                                         // (exit reason "Insufficient margin") -- this
                                         // is NOT a margin call, it means the combo
                                         // never actually traded at this lot size
    std::optional<std::chrono::year_month_day> first_margin_call_date;
    double final_capital = 0.0;
    double max_drawdown_pct = 0.0;  // 0..1, peak-to-trough on the capital_after path
    bool safe = true;               // margin_call_count == 0 && insufficient_margin_count == 0

    // Cost/risk context, averaged over trades that actually filled (lot_size
    // > 0 -- excludes "Insufficient margin" zero-fills from the average so
    // they don't just dilute it toward zero).
    double dollar_risk_per_trade = 0.0;  // stoploss_points * lot_size * specs.point_value:
                                          // the $ lost if a single trade's stop is hit at
                                          // the REQUESTED size (not scaled down)
    double avg_commission_usd = 0.0;
    double avg_slippage_usd = 0.0;
    double cost_pct_of_risk = 0.0;  // (avg_commission_usd + avg_slippage_usd) / dollar_risk_per_trade,
                                     // i.e. how much of the money at risk on a stopped-out
                                     // trade gets eaten by cost alone -- the number that
                                     // answers "does a tight stop make costs bite harder"

    // Take-profit context. take_profit_multiplier is a hardcoded, global
    // config value (trading.take_profit_multiplier in
    // strategies/<strategy_name>/config.json) -- NOT swept, same
    // as commission_per_lot_usd. dollar_reward_per_trade is simply
    // dollar_risk_per_trade x that multiplier; take_profit_hit_rate is
    // measured directly from the same backtest already run for this cell
    // (fraction of filled trades whose exit reason was "Take profit" --
    // simulator.cpp's take-profit check).
    double dollar_reward_per_trade = 0.0;
    int take_profit_hit_count = 0;
    double take_profit_hit_rate = 0.0;  // 0..1, take_profit_hit_count / filled trade count
};

struct SizingSweepResult {
    std::string symbol;
    double base_stoploss_points = 0.0;  // the symbol's current config value, for reference
    double base_lot_size = 0.0;
    double take_profit_multiplier = 0.0;  // hardcoded, not swept -- 0 if enable_take_profit is off
    std::vector<SizingGridCell> cells;
};

// Runs the full grid for one symbol. Pre-warms the same process-wide caches
// core::rolling's window sweep does (core::platform::prewarm_shared_caches)
// before dispatching cells across sweep_config.cores workers
// (core::platform::run_jobs_parallel) — see core/platform/parallel_jobs.h for
// why the pre-warm step is required, not optional, once cells run in parallel.
SizingSweepResult run_sizing_sweep(const std::string& symbol, const SizingSweepConfig& sweep_config,
                                    bool verbose = true);

}  // namespace core::sizing
