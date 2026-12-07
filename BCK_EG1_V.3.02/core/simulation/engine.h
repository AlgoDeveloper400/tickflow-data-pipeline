// C++ port of core/simulation/engine.py's run_backtest() and
// run_portfolio_backtest() (Python engine).
//
// run_backtest(): loads every actionable signal for one symbol year by year,
// runs each signal day through core::simulation::run_intraday_trades, and
// accumulates capital across days with an optional max-drawdown stop.
//
// run_portfolio_backtest(): the shared-account multi-symbol version — same
// year-by-day loop, but each day is one core::simulation::run_portfolio_day
// call across every symbol sharing one cash/margin pool.
//
// Both go through core::strategy (core/strategy/active_strategy.h), which
// dispatches to whichever strategy config.json's top-level "strategy_name"
// names -- not hardcoded to one strategy module, unlike engine.py, where
// even though Python's run_backtest() takes a `strategy: Strategy` parameter
// for get_signals(), its max_trades_per_day/max_trades_per_week/
// get_signal_years calls are hardcoded imports from one strategy module
// regardless of which Strategy subclass is passed in. The `strategy`/
// `signal_frame` Python parameters are dropped here since nothing in
// engine.py's body ever uses them.
#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include "core/execution/execution_quality.h"
#include "core/metrics/metrics.h"
#include "core/news/holiday_module.h"
#include "core/news/news_module.h"
#include "core/simulation/intraday_session.h"
#include "core/simulation/portfolio_sim.h"
#include "core/strategy/strategy.h"

namespace core::simulation {

// One filled trade, in the shape Python's run_backtest() builds up into
// trades_df columns (date/max_trades_per_week added on top of what
// DayTradeResult already carries per fill).
struct Trade {
    std::chrono::year_month_day date;
    DayTradeResult fill;
    std::optional<int> max_trades_per_week;
};

struct BacktestMetrics {
    core::metrics::AllMetrics core;
    int total_trades = 0;
    double win_rate = 0.0;
    double final_capital = 0.0;
    bool stopped_early = false;
    std::string stop_reason;
};

struct BacktestResult {
    std::vector<Trade> trades;
    BacktestMetrics metrics;  // default-constructed (all zero) when trades is empty
};

// Every field left at its default is resolved from config.json exactly like
// Python's `= None` defaults (get_trading_params()/get_execution_profile()/
// get_commission_per_lot_usd()).
struct BacktestOptions {
    std::optional<double> initial_capital;
    std::optional<double> max_drawdown_stop;  // accepts either a fraction (0.30) or a percent (30.0), like Python
    std::optional<core::execution::ExecutionProfile> execution_profile;
    std::optional<double> commission_per_lot_usd;
    bool verbose = true;
    std::optional<std::vector<int>> years;
    std::optional<std::chrono::year_month_day> tick_start_date;
    std::optional<std::chrono::year_month_day> tick_end_date;
    // nullptr = resolve the process-wide shared filter internally (matches
    // Python's news_filter=None branch); pass one in to reuse an
    // already-loaded filter across multiple calls.
    core::news::NewsFilter* news_filter = nullptr;
    // Overrides every loaded signal's TradeSignal::stoploss_points /
    // ::lot_size (normally fixed per-symbol in the strategy's config.json —
    // see signal_provider.cpp). For core::sizing's stoploss/lot-size sweep,
    // which needs to run the same signal set under many different values
    // without touching the on-disk config. nullopt (the default) changes
    // nothing — every existing caller is unaffected.
    std::optional<double> stoploss_points_override;
    std::optional<double> lot_size_override;

    // Same idea, for core::sizing's breakeven/trailing-stop sweep. Both are
    // multipliers of stop_distance (see simulator.cpp's breakeven_enabled /
    // trail_offset), normally gated on the strategy config's enable_breakeven
    // / enable_trailing_stop flags (signal_provider.cpp) -- nullopt here
    // changes nothing (config decides); 0.0 forces the feature OFF regardless
    // of config; >0.0 forces it ON at that multiplier regardless of config.
    std::optional<double> breakeven_multiplier_override;
    std::optional<double> trailing_stop_multiplier_override;
};

BacktestResult run_backtest(const std::string& symbol, const BacktestOptions& options = {});

// One symbol_jobs entry — mirrors Python's dict {symbol, strategy, years,
// tick_start_date, tick_end_date}. `strategy` is dropped for the same reason
// it's dropped from BacktestOptions (see file header comment).
struct PortfolioSymbolJob {
    std::string symbol;
    std::optional<std::vector<int>> years;
    std::optional<std::chrono::year_month_day> tick_start_date;
    std::optional<std::chrono::year_month_day> tick_end_date;
};

// One filled trade from the shared account, in the shape Python's
// run_portfolio_backtest() builds up into trades_df columns.
struct PortfolioTrade {
    std::chrono::year_month_day date;
    PortfolioDayTrade fill;  // includes .symbol
    std::optional<int> max_trades_per_week;
};

struct PortfolioBacktestResult {
    std::vector<PortfolioTrade> trades;
    BacktestMetrics metrics;
};

// Unlike BacktestOptions, Python's run_portfolio_backtest() doesn't take
// execution_profile/commission_per_lot_usd overrides — always resolves them
// from config.json.
struct PortfolioBacktestOptions {
    std::optional<double> initial_capital;
    std::optional<double> max_drawdown_stop;
    bool verbose = true;
};

PortfolioBacktestResult run_portfolio_backtest(const std::vector<PortfolioSymbolJob>& symbol_jobs,
                                                const PortfolioBacktestOptions& options = {});

}  // namespace core::simulation
