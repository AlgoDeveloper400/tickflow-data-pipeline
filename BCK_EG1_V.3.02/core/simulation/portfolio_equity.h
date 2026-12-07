// C++ port of core/simulation/portfolio_equity.py (Python engine).
// Combined equity and margin-call checks while multiple portfolio positions
// (across different symbols, one shared account) are open.
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>

#include "core/data/data_loader.h"
#include "core/strategy/strategy.h"

namespace core::simulation {

// Optional [start, end] tick-date window for a symbol, matching Python's
// tick_bounds dict[str, tuple[date | None, date | None]].
struct TickBounds {
    std::optional<std::chrono::year_month_day> start;
    std::optional<std::chrono::year_month_day> end;
};

// One shared-account open position. Owned by core::simulation::run_portfolio_day
// (portfolio_sim.h) — declared here because portfolio_equity's functions
// operate on it (Python's version is a generic dict; this is the typed
// equivalent of every key portfolio_sim.py/portfolio_equity.py actually read
// or wrote on that dict).
struct OpenPosition {
    std::string symbol;
    core::strategy::TradeSignal signal;
    std::string direction;
    double entry_price = 0.0;
    std::optional<int64_t> entry_dt_ms;
    double filled_lots = 0.0;
    double margin_used = 0.0;
    std::optional<int64_t> exit_dt_ms;
    double pnl = 0.0;
    std::string reason;
    double commission_usd = 0.0;
    double slippage_usd = 0.0;
    double entry_spread = 0.0;
    double exit_spread = 0.0;
    double spread_cost_usd = 0.0;
    double gross_pnl = 0.0;
    // Set from simulate_trade()'s own result at open time (core/simulation/
    // portfolio_sim.cpp) -- carried through unchanged by the on_margin_call
    // close path's `OpenPosition closed = pos;` copy, same as every other
    // field here. Matches DayTradeResult's identical fields on the single-
    // symbol path (core/simulation/intraday_session.h).
    int iceberg_slices = 1;
    std::string iceberg_chunks;
    // Intra-trade swing from simulate_trade()'s result (see simulator.h), carried
    // through unchanged like every other field here.
    double mae_usd = 0.0;
    double mfe_usd = 0.0;
    double risk_usd = 0.0;
    std::string open_pnl_path;
};

double position_unrealized(const std::string& direction, double entry_price, std::optional<double> bid,
                            std::optional<double> ask, double lots, double point_value);

double position_close_pnl(const std::string& direction, double entry_price, double exit_price, double lots,
                           double point_value, double commission_per_lot_usd);

// Last bid/ask at or before ts_ms, read from that day's cached tick data.
// {nullopt, nullopt} if there's no tick data for the day, or no tick at/before ts_ms.
std::pair<std::optional<double>, std::optional<double>> quote_at(
    const std::string& symbol, int64_t ts_ms, const std::unordered_map<std::string, TickBounds>& tick_bounds);

// cash plus every open position's unrealized PnL, marked at `ts_ms`.
double book_equity(double cash, const std::unordered_map<int, OpenPosition>& open_positions,
                    const std::unordered_map<std::string, core::data::SymbolSpecs>& specs_by_symbol, int64_t ts_ms,
                    const std::unordered_map<std::string, TickBounds>& tick_bounds);

// One combined margin-stop check at the end of an open window (no tick-by-tick
// sweep — matches Python exactly, including that Python's own `from_ts`
// parameter is accepted but never read in the body; dropped here rather than
// carried over as dead state). If combined equity / total margin used drops
// below margin_stop_pct, force-closes every open position at `to_ts_ms` and
// reports each one to close_trade_fn(pos, ts_ms, pnl, "Portfolio margin call").
// Positions are removed from open_positions on force-close.
void monitor_open_positions(
    double cash, std::unordered_map<int, OpenPosition>& open_positions,
    const std::unordered_map<std::string, core::data::SymbolSpecs>& specs_by_symbol, int64_t to_ts_ms,
    const std::unordered_map<std::string, TickBounds>& tick_bounds, double margin_stop_pct,
    double commission_per_lot_usd,
    const std::function<bool(const OpenPosition&, int64_t ts_ms, double pnl, const std::string& reason)>&
        close_trade_fn);

}  // namespace core::simulation
