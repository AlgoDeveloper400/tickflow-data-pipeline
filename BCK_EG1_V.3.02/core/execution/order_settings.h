// C++ port of core/execution/order_settings.py (Python engine).
// Order execution settings and the entry/exit rule builders that consume them.
//
// get_order_settings() below takes the root + strategy "trading" config
// sections as plain nlohmann::json parameters (dependency injection) rather
// than reaching into a specific strategy module the way the Python version's
// _strategy_trading_cfg() does — keeps core::execution from depending on any
// particular strategy. NOT ported: format_order_settings_banner() (just a
// log-formatting convenience over get_order_settings()).
#pragma once

#include <optional>
#include <string>

#include "nlohmann/json.hpp"

namespace core::execution {

// Live-style order rules. Same struct used by single-symbol and portfolio paths.
//
// stop_fill_min_delay_ticks: after a stop trigger, wait at least N extra
// ticks before taking the market fill price (reduces optimistic same-tick
// fills).
struct OrderExecutionSettings {
    std::string entry_order_type = "stop";
    std::optional<double> entry_limit_price;
    std::optional<double> entry_limit_offset_points;
    std::string exit_order_type = "stop";
    int stop_fill_min_delay_ticks = 0;
    bool reject_invalid_stop_limit = true;

    // "stop_order"/"stop_market" normalize to "stop"; everything else is
    // just lowercased/trimmed.
    std::string normalized_entry_type() const;

    // One-line summary for engine startup logs (matches Python's .summary()).
    std::string summary() const;
};

// A resolved order — the C++ equivalent of the Python engine's rule dict.
// Only the fields relevant to `type` are meaningfully populated, matching
// which keys Python's dict would have held (e.g. a "stop" rule only sets
// `price`; a "stop_limit" rule sets `stop_price` and `limit_price` instead).
struct OrderRule {
    std::string type;           // "market", "limit", "stop", "stop_limit", or "window_extreme"
    std::string start_time;     // HH:MM:SS
    std::optional<std::string> time;         // set for "market" (mirrors rule["time"])
    std::optional<double> price;             // set for "limit"/"stop" (and the fallback branch)
    std::optional<double> stop_price;        // set for "stop_limit"
    std::optional<double> limit_price;       // set for "stop_limit"
    std::optional<std::string> window_start; // set for "window_extreme" (HH:MM:SS)
    std::optional<std::string> window_end;   // set for "window_extreme" (HH:MM:SS)
};

// Builds the entry rule for a new position. Returns std::nullopt when
// stop_limit geometry is invalid under reject_invalid_stop_limit (no fake
// fill) — mirrors Python returning None.
std::optional<OrderRule> build_entry_rule(const OrderExecutionSettings& settings,
                                           double stop_price,
                                           const std::string& start_time,
                                           const std::string& direction);

// Builds the exit rule for a stop-based close (SL, breakeven, trail,
// signal-file EXIT rows). News / take-profit / daily hard close / margin
// call are always immediate market exits and are not built here.
//
// close_direction: "sell" to close a long, "buy" to close a short.
std::optional<OrderRule> build_protective_exit_rule(const OrderExecutionSettings& settings,
                                                      double stop_price,
                                                      const std::string& start_time,
                                                      const std::string& close_direction);

// Merges order settings from root config + optional strategy config (later
// wins), matching the Python engine's precedence order: engine defaults ->
// root "trading" section -> strategy "trading" section. Both parameters are
// the "trading" object itself (i.e. config["trading"]), not the whole config.
OrderExecutionSettings get_order_settings(const nlohmann::json& root_trading_cfg,
                                           const nlohmann::json* strategy_trading_cfg = nullptr);

}  // namespace core::execution
