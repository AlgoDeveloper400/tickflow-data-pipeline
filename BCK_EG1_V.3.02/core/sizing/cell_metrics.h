// Shared per-cell metrics computation for core::sizing's grid sweeps
// (stoploss/lot-size in sizing_sweep.h, breakeven/trailing-stop in
// breakeven_trailing_sweep.h). Both sweeps run one core::simulation::run_backtest()
// per grid cell and need the exact same derived numbers out of the result --
// margin safety, cost, take-profit reward/hit-rate -- so that logic lives
// here once instead of twice.
#pragma once

#include <chrono>
#include <optional>

#include "core/simulation/engine.h"

namespace core::sizing {

struct CellMetrics {
    int total_trades = 0;
    int margin_call_count = 0;         // requested size opened, then got force-closed
                                        // by adverse price movement (simulator.cpp's
                                        // margin_stop_pct check, exit reason "Margin call")
    int insufficient_margin_count = 0;  // requested size couldn't even open the broker
                                         // minimum against available margin (exit reason
                                         // "Insufficient margin") -- NOT a margin call,
                                         // means the combo never actually traded
    std::optional<std::chrono::year_month_day> first_margin_call_date;
    double final_capital = 0.0;
    double max_drawdown_pct = 0.0;  // 0..1, peak-to-trough on the capital_after path
    bool safe = true;               // margin_call_count == 0 && insufficient_margin_count == 0

    // Averaged over trades that actually filled (lot_size > 0 -- excludes
    // "Insufficient margin" zero-fills so they don't dilute the average toward zero).
    double avg_commission_usd = 0.0;
    double avg_slippage_usd = 0.0;
    double cost_pct_of_risk = 0.0;  // (avg_commission_usd + avg_slippage_usd) / dollar_risk_per_trade

    double dollar_reward_per_trade = 0.0;  // dollar_risk_per_trade x take_profit_multiplier
    int take_profit_hit_count = 0;
    double take_profit_hit_rate = 0.0;  // 0..1, take_profit_hit_count / filled trade count
};

// dollar_risk_per_trade is the cell's own risk figure (stoploss_points x
// lot_size x specs.point_value for the caller's actual override values --
// computed by the caller, not here, since the two sweeps derive it
// differently: sizing_sweep varies stoploss/lot directly, while
// breakeven_trailing_sweep holds them fixed at the symbol's base config).
CellMetrics compute_cell_metrics(const core::simulation::BacktestResult& backtest_result,
                                  double dollar_risk_per_trade, double take_profit_multiplier,
                                  double initial_capital);

}  // namespace core::sizing
