// Breakeven / trailing-stop sizing sweep: for one symbol, grid-search
// breakeven_multiplier x trailing_stop_multiplier and report the same safety/
// cost/reward numbers sizing_sweep.h does — see that header for why
// margin_call_count is the safety signal, not profit.
//
// Deliberately a SEPARATE grid from sizing_sweep's stoploss_points x lot_size
// one, not a 4-way cross product with it: both breakeven_multiplier and
// trailing_stop_multiplier are themselves multipliers of stop_distance (see
// simulator.cpp), so crossing all four would be stoploss_steps x lot_steps x
// breakeven_steps x trailing_steps cells — at the defaults (10x10x10x10)
// that's 100x this module's own already-substantial runtime. Instead this
// sweep holds stoploss_points/lot_size FIXED at the symbol's base config
// values ("paired with the stoploss and TP logic" per the user's own framing)
// and only varies breakeven/trailing — same ~100-cell, ~2-3 minute cost as
// sizing_sweep.h's grid, run as a second pass over the SAME base position.
//
// Reuses core::simulation::run_backtest() unmodified (via its new
// breakeven_multiplier_override/trailing_stop_multiplier_override) and
// core::sizing::compute_cell_metrics() (cell_metrics.h) for the per-cell
// numbers — no logic duplicated from sizing_sweep.cpp.
#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <vector>

namespace core::sizing {

// From config.json's "sizing_sweep" section, same section sizing_sweep.h's
// config lives in (see get_sizing_sweep_config()). Ranges are RELATIVE to the
// symbol's own current breakeven_multiplier/trailing_stop_multiplier in
// strategies/<strategy_name>/config.json -- 2.0 and 1.0 as
// shipped -- the SAME "hardcoded parameters" anchor the user asked for on the
// stoploss/lot/take-profit sweeps. 0 (fully disabled, matching the shipped
// enable_breakeven/enable_trailing_stop: false) is always included as an
// extra explicit grid point on each axis, since that's the currently-live
// configuration and a real point of comparison, not just an edge case.
struct BreakevenTrailingSweepConfig {
    double breakeven_multiplier_min = 0.5;
    double breakeven_multiplier_max = 2.0;
    int breakeven_steps = 6;
    double trailing_multiplier_min = 0.5;
    double trailing_multiplier_max = 2.0;
    int trailing_steps = 6;
    int cores = 1;

    double target_risk_min_usd = 35.0;  // same band as sizing_sweep.h, for the same
    double target_risk_max_usd = 50.0;  // highlight-on-chart purpose (dollar risk here
                                         // is constant across the grid since stoploss/lot
                                         // are fixed -- the highlight is a single pass/fail
                                         // per symbol, not a shape on the grid).
};

BreakevenTrailingSweepConfig load_breakeven_trailing_sweep_config();

struct BreakevenTrailingGridCell {
    double breakeven_multiplier = 0.0;  // 0 = enable_breakeven forced OFF for this cell
    double trailing_multiplier = 0.0;   // 0 = enable_trailing_stop forced OFF for this cell

    int total_trades = 0;
    int margin_call_count = 0;
    int insufficient_margin_count = 0;
    std::optional<std::chrono::year_month_day> first_margin_call_date;
    double final_capital = 0.0;
    double max_drawdown_pct = 0.0;
    bool safe = true;

    double avg_commission_usd = 0.0;
    double avg_slippage_usd = 0.0;
    double cost_pct_of_risk = 0.0;
    double dollar_reward_per_trade = 0.0;
    int take_profit_hit_count = 0;
    double take_profit_hit_rate = 0.0;
};

struct BreakevenTrailingSweepResult {
    std::string symbol;
    double stoploss_points = 0.0;   // fixed for every cell -- the symbol's base config value
    double lot_size = 0.0;          // fixed for every cell -- the symbol's base config value
    double dollar_risk_per_trade = 0.0;  // fixed -- same formula as sizing_sweep.h, constant
                                          // here since stoploss/lot don't vary in this sweep
    double base_breakeven_multiplier = 0.0;  // the symbol's current config value, for reference
                                              // (0 if enable_breakeven is currently off)
    double base_trailing_multiplier = 0.0;   // ditto, trailing_stop
    double take_profit_multiplier = 0.0;     // hardcoded, not swept -- same as sizing_sweep.h
    std::vector<BreakevenTrailingGridCell> cells;
};

// Runs the full grid for one symbol, holding stoploss_points/lot_size fixed
// at the symbol's base config values. Same prewarm-then-parallel-dispatch
// pattern as run_sizing_sweep (core/platform/parallel_jobs.h).
BreakevenTrailingSweepResult run_breakeven_trailing_sweep(const std::string& symbol,
                                                            const BreakevenTrailingSweepConfig& sweep_config,
                                                            bool verbose = true);

}  // namespace core::sizing
