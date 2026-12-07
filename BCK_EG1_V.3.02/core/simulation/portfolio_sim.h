// C++ port of core/simulation/portfolio_sim.py (Python engine).
// Shared-account portfolio simulation: one calendar day where multiple
// symbols can hold overlapping positions against one pool of cash/margin.
//
// Like core/simulation/engine.cpp, this goes through core::strategy
// (core/strategy/active_strategy.h) for max_trades_per_day/week,
// margin_stop_out_percent, random_daily_signal_settings, and per-symbol
// order/iceberg/market-depth settings, rather than taking them as
// parameters -- which strategy actually answers those calls is whatever
// config.json's strategy_name names, not hardcoded here.
#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/data/data_loader.h"
#include "core/execution/execution_quality.h"
#include "core/execution/order_fills.h"
#include "core/news/news_module.h"
#include "core/simulation/portfolio_equity.h"
#include "core/strategy/strategy.h"
#include "core/strategy/trade_limits.h"

namespace core::simulation {

struct PortfolioDayTrade {
    core::strategy::TradeSignal signal;
    std::string symbol;
    double pnl = 0.0;
    std::string reason;
    double entry = 0.0;
    double lot_size = 0.0;
    std::optional<int64_t> entry_dt_ms;
    std::optional<int64_t> exit_dt_ms;
    double capital_after = 0.0;
    double commission_usd = 0.0;
    double slippage_usd = 0.0;
    double entry_spread = 0.0;
    double exit_spread = 0.0;
    double spread_cost_usd = 0.0;
    double gross_pnl = 0.0;
    // Mirrors DayTradeResult's identical fields on the single-symbol path
    // (core/simulation/intraday_session.h) -- copied from OpenPosition in
    // to_day_trade() (portfolio_sim.cpp).
    int iceberg_slices = 1;
    std::string iceberg_chunks;
    // Intra-trade swing (see core/simulation/simulator.h), copied from OpenPosition.
    double mae_usd = 0.0;
    double mfe_usd = 0.0;
    double risk_usd = 0.0;
    std::string open_pnl_path;
};

// One calendar day on a shared account: symbols can overlap in time.
//
// Decision times are the earliest unattempted signal bar across symbols. At
// each time, close any legs whose exit is due, then open at most one new leg
// (one per symbol max). Sizing uses combined free margin (equity minus used
// margin).
//
// max_total_signals_per_day (optional): caps NEW trades opened across ALL
// symbols combined for this calendar day. std::nullopt = unlimited. When
// set, once the cap is hit, any remaining signals from other symbols that
// day are skipped (not deferred).
//
// use_priority: when true (default), same-timestamp ties among symbols are
// broken by priority_by_symbol (lower value = higher priority = the order of
// `symbols` in config.json). When false, priority is removed — earliest
// signal time still wins as before, but exact ties are broken by an
// unseeded RNG (matches Python's own tie_rng = random.Random(), which is
// itself not reproducible run-to-run — this path is not, and cannot be,
// cross-checked bit-exact against Python either way).
//
// ticks_by_symbol / news_masks: a symbol absent from the map means "no data"
// (Python's `None` entries) — matches ticks_by_symbol.get(sym) /
// news_masks.get(sym) returning None for a missing key.
std::pair<std::vector<PortfolioDayTrade>, double> run_portfolio_day(
    std::chrono::year_month_day trade_date, const std::vector<std::string>& symbols,
    const std::unordered_map<std::string, std::vector<core::strategy::TradeSignal>>& signals_by_symbol,
    const std::unordered_map<std::string, core::execution::TickArrays>& ticks_by_symbol,
    const std::unordered_map<std::string, core::data::SymbolSpecs>& specs_by_symbol,
    const std::unordered_map<std::string, int>& priority_by_symbol,
    const std::unordered_map<std::string, TickBounds>& tick_bounds, double cash,
    const core::execution::ExecutionProfile& execution_profile, double commission_per_lot_usd, double leverage,
    const std::unordered_map<std::string, std::vector<bool>>& news_masks, core::news::NewsFilter* news_filter,
    core::strategy::WeeklyTradeBudget* weekly_budget, std::optional<int> max_total_signals_per_day,
    bool use_priority, double lot_size_multiplier = 1.0);

}  // namespace core::simulation
