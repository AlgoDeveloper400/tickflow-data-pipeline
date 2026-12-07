// C++ port of core/simulation/intraday_session.py (Python engine).
// Per-symbol intraday trade sequencing — fills up to max_signals_per_day for
// one symbol on one day, respecting max_signals_per_week when configured.
#pragma once

#include <chrono>
#include <optional>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/data/data_loader.h"
#include "core/execution/order_fills.h"
#include "core/news/holiday_module.h"
#include "core/news/news_module.h"
#include "core/simulation/simulator.h"
#include "core/strategy/strategy.h"
#include "core/strategy/trade_limits.h"

namespace core::simulation {

// Reasons simulate_trade() can return with pnl==0 that mean "never actually
// opened a position" (vs. a real zero-pnl fill) — shared with
// core::simulation::run_portfolio_day, which applies the same filter.
extern const std::unordered_set<std::string> kSkipReasons;

// Stable id for a signal's dedup/attempted-tracking sets: (bar_time, direction).
// Python's key also includes metadata["stop_price"], but no strategy ported so
// far ever sets that field — omitted here since it would always compare equal.
using SignalKey = std::pair<std::string, std::string>;
SignalKey signal_key(const core::strategy::TradeSignal& sig);

// When the entry stop order arms (H1 bar time from signal file).
int64_t signal_entry_timestamp_ms(const core::strategy::TradeSignal& sig, std::chrono::year_month_day trade_date);

// Earliest signal bar time in `pool` not yet attempted, at or after flat_after.
std::optional<int64_t> next_arm_time(const std::vector<core::strategy::TradeSignal>& pool,
                                      std::chrono::year_month_day trade_date, std::optional<int64_t> flat_after,
                                      const std::set<SignalKey>& attempted);

// Signals from `pool` that exist by as_of (bar time <= as_of), not yet tried,
// that can arm after we're flat (bar time >= flat_after), and aren't news-blocked.
std::vector<const core::strategy::TradeSignal*> knowable_signals(
    const std::vector<core::strategy::TradeSignal>& pool, std::chrono::year_month_day trade_date, int64_t as_of,
    std::optional<int64_t> flat_after, const std::set<SignalKey>& attempted, core::news::NewsFilter* news_filter,
    const std::string& symbol);

// Ticks (and, via mask_from, an aligned boolean mask) at or after start_ms.
core::execution::TickArrays ticks_from(const core::execution::TickArrays& ticks, int64_t start_ms);
std::vector<bool> mask_from(const std::vector<bool>& mask, const core::execution::TickArrays& full_ticks,
                             int64_t start_ms);

struct DayTradeResult {
    core::strategy::TradeSignal signal;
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
    int iceberg_slices = 1;
    std::string iceberg_chunks;
    // Intra-trade swing, copied from TradeSimulationResult (core/simulation/simulator.h).
    double mae_usd = 0.0;
    double mfe_usd = 0.0;
    double risk_usd = 0.0;
    std::string open_pnl_path;
};

struct IntradaySessionSettings {
    SimulateTradeSettings sim_settings;
    int max_signals_per_day = 1;
    std::optional<int> max_signals_per_week;

    // See signal_provider.h: unreachable with this engine's only ported
    // strategy (random_daily_signals is never set true in its config.json),
    // so this path is implemented but not verified against real Python output.
    bool randomize_daily_signals = false;
    std::optional<int64_t> random_seed;
};

// Fills up to settings.max_signals_per_day for `symbol` on `trade_date`.
// Returns {trades, capital_after_all_fills}. lot_size_multiplier: see
// simulate_trade() / core/execution/lot_scaling.h -- resolved once by the
// caller (from capital as of the START of this day) and applied to every
// fill today, not recomputed trade-by-trade within the day.
std::pair<std::vector<DayTradeResult>, double> run_intraday_trades(
    std::chrono::year_month_day trade_date, const core::execution::TickArrays& day_ticks,
    const std::vector<core::strategy::TradeSignal>& candidates, const std::string& symbol,
    const core::data::SymbolSpecs& specs, double capital, const core::execution::ExecutionProfile& profile,
    double commission_per_lot_usd, double leverage, const IntradaySessionSettings& settings,
    core::news::NewsFilter* news_filter = nullptr, const std::vector<bool>* news_blocked = nullptr,
    core::strategy::WeeklyTradeBudget* weekly_budget = nullptr, core::news::HolidayFilter* holiday_filter = nullptr,
    double lot_size_multiplier = 1.0);

}  // namespace core::simulation
