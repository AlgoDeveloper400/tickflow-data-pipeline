// C++ port of core/execution/order_fills.py (Python engine).
// Tick-based order matching for entries and exits (live-style bid/ask semantics).
//
// Supported order types (OrderRule.type):
//   market         - fill at first tick on/after start_time (market)
//   stop           - stop-market: trigger then fill at market (aliases normalized in order_settings.h)
//   limit          - limit order at `price`
//   stop_limit     - stop triggers at `stop_price`, then limit at `limit_price`
//   window_extreme - breakout stop-market from the window's high (buy) or low (sell)
//
// Buy fills use Ask; sell fills use Bid. Slippage and tick delay come from
// ExecutionProfile (see execution_quality.h).
#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/data/data_loader.h"
#include "core/execution/execution_quality.h"
#include "core/execution/order_settings.h"

namespace core::execution {

struct FillResult {
    double price;
    int tick_index;
};

// Parallel arrays extracted from one day's ticks, for index-based matching
// (the C++ equivalent of the Python engine's ask/bid numpy arrays + dt_values).
struct TickArrays {
    std::vector<int64_t> ts_ms;
    std::vector<double> bid;
    std::vector<double> ask;
};

TickArrays to_tick_arrays(const std::vector<core::data::Tick>& ticks);

// Direction used to close an open leg (opposite of the position direction).
std::string close_direction(const std::string& position_direction);

// --- individual order-type matchers -----------------------------------

std::optional<FillResult> match_market_order(int start_idx,
                                              const std::string& direction,
                                              const TickArrays& ticks,
                                              const ExecutionProfile& profile,
                                              std::chrono::year_month_day trade_date,
                                              bool is_entry,
                                              const OrderExecutionSettings* settings = nullptr,
                                              std::optional<int64_t> expire_at_ms = std::nullopt,
                                              std::optional<int> end_exclusive = std::nullopt);

// Stop-market: buy when Ask >= stop; sell when Bid <= stop; fill at market.
std::optional<FillResult> match_stop_market_order(int start_idx,
                                                    double stop_price,
                                                    const std::string& direction,
                                                    const TickArrays& ticks,
                                                    const ExecutionProfile& profile,
                                                    std::chrono::year_month_day trade_date,
                                                    bool is_entry,
                                                    const OrderExecutionSettings* settings = nullptr,
                                                    std::optional<int64_t> expire_at_ms = std::nullopt,
                                                    std::optional<int> end_exclusive = std::nullopt);

// Limit: buy when Ask <= limit; sell when Bid >= limit; fill at touch price.
std::optional<FillResult> match_limit_order(int start_idx,
                                             double limit_price,
                                             const std::string& direction,
                                             const TickArrays& ticks,
                                             const ExecutionProfile& profile,
                                             std::chrono::year_month_day trade_date,
                                             bool is_entry,
                                             const OrderExecutionSettings* settings = nullptr,
                                             std::optional<int64_t> expire_at_ms = std::nullopt,
                                             std::optional<int> end_exclusive = std::nullopt);

// Stop-limit: stop arms the order; limit must fill after arm or no fill.
std::optional<FillResult> match_stop_limit_order(int start_idx,
                                                   double stop_price,
                                                   double limit_price,
                                                   const std::string& direction,
                                                   const TickArrays& ticks,
                                                   const ExecutionProfile& profile,
                                                   std::chrono::year_month_day trade_date,
                                                   bool is_entry,
                                                   const OrderExecutionSettings* settings = nullptr,
                                                   std::optional<int64_t> expire_at_ms = std::nullopt,
                                                   std::optional<int> end_exclusive = std::nullopt);

// Breakout stop-market from the window [window_start, window_end]'s high
// (buy) or low (sell). std::nullopt if the window itself has no ticks, or if
// the resulting stop-market never fills.
std::optional<FillResult> match_window_extreme_order(const TickArrays& ticks,
                                                       const std::string& direction,
                                                       const std::string& window_start,
                                                       const std::string& window_end,
                                                       const ExecutionProfile& profile,
                                                       std::chrono::year_month_day trade_date,
                                                       bool is_entry,
                                                       const OrderExecutionSettings* settings = nullptr,
                                                       std::optional<int64_t> expire_at_ms = std::nullopt);

// Matches one pending order rule against the day's ticks. Unfilled orders
// cannot fill at or after expire_at_ms (typically the daily hard-time-exit).
// Returns std::nullopt if not filled. Throws std::invalid_argument for an
// unrecognized (or not-yet-ported, e.g. "window_extreme") rule type.
std::optional<FillResult> resolve_order_fill(const TickArrays& ticks,
                                              const std::string& direction,
                                              const OrderRule& rule,
                                              const ExecutionProfile& profile,
                                              std::chrono::year_month_day trade_date,
                                              bool is_entry = true,
                                              const OrderExecutionSettings* settings = nullptr,
                                              std::optional<int64_t> expire_at_ms = std::nullopt);

// First tick index in (from_idx, to_idx] where the protective stop triggers
// (long: bid <= stop; short: ask >= stop). std::nullopt if it never does.
std::optional<int> match_protective_stop_exit(int from_idx,
                                               int to_idx,
                                               double stop_price,
                                               const std::string& position_direction,
                                               const TickArrays& ticks);

}  // namespace core::execution
