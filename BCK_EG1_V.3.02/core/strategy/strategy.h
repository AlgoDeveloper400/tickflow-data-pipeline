// C++ port of core/strategy/strategy.py (Python engine).
// Universal trade instruction — the output of any strategy's signal loading,
// and the input the simulation engine consumes.
#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/execution/order_settings.h"

namespace core::strategy {

// The Python engine's TradeSignal.entry_rule/exit_rule/stop_rule are generic
// dicts that could in principle hold any order_fills.py rule shape,
// including strategy-specific ones this engine hasn't ported (e.g.
// "window_opposite_extreme"). In practice every signal this C++ engine
// currently loads (the bundled file-signal strategies) only ever produces "market"
// entry / "fixed_time" exit rules and an always-empty stop_rule, so
// core::execution::OrderRule (already a strict superset of what's used) is
// reused directly here instead of inventing a separate generic-dict type.
struct TradeSignal {
    std::chrono::year_month_day date;
    std::string direction;  // "buy" or "sell"

    core::execution::OrderRule entry_rule;
    core::execution::OrderRule exit_rule;
    std::optional<core::execution::OrderRule> stop_rule;  // empty for every signal ported so far

    double risk_per_trade = 0.0;
    std::optional<double> stoploss_points;
    std::optional<double> lot_size;
    std::optional<std::string> stoploss_size;
    std::optional<double> breakeven_multiplier;
    std::optional<double> take_profit_multiplier;
    std::optional<double> trailing_stop_multiplier;

    // Matches the specific fields signal_provider.py's _signal_metadata_from_row
    // actually populates for file-based signals (a typed
    // struct here instead of Python's generic metadata dict).
    struct Metadata {
        std::string symbol;
        std::string order_execution_summary;
        std::string bar_time;        // ISO 8601 datetime string
        std::string entry_datetime;  // same value as bar_time for this strategy
        std::string entry_time;      // HH:MM:SS
        std::string exit_time;       // HH:MM:SS
        std::string signal_direction;  // raw "BUY"/"SELL" from the signal file
        std::optional<double> clean_probability;
        std::optional<double> direction_prob_up;
        std::optional<std::string> actual_pattern;
        std::optional<std::string> actual_direction;

        // core::strategy::signal_file_exits support. The bundled strategies
        // never populate these (their signal files have no SignalType/EntryDateTime/
        // StopPrice columns), but they're here for any future strategy that does.
        // Each pair is (bar_time ISO string, stop_price), pre-sorted by bar_time.
        std::vector<std::pair<std::string, double>> signal_exits;
        int exit_delay_hours = 0;
    };
    std::optional<Metadata> metadata;
};

}  // namespace core::strategy
