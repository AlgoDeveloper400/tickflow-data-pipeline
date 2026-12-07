// C++ port of core/strategy/signal_file_exits.py (Python engine).
// Causal exits from signal-file EXIT rows (no future lookahead).
//
// NOTE: the bundled strategies' signal files have no
// SignalType/EntryDateTime/StopPrice columns, so their signals never populate
// TradeSignal::Metadata::signal_exits — this path is currently unreachable
// with the bundled strategies, and so is NOT covered by an end-to-end test. It's implemented
// in full (not stubbed) for any future strategy that does use signal-file
// EXIT rows, straight from the Python source.
#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "core/strategy/strategy.h"

namespace core::strategy {

inline constexpr const char* kSignalExitReason = "Signal exit";

struct SignalFileExit {
    int tick_index;
    double stop_price;
};

// If a file EXIT fires on or before tick_idx (causal), returns the trigger
// tick index and stop price. `consumed` tracks which exit bar_times have
// already been used (by their ISO string key) across calls for one trade.
std::optional<SignalFileExit> find_signal_file_exit_idx(const TradeSignal& signal,
                                                          int entry_idx,
                                                          int tick_idx,
                                                          const std::vector<int64_t>& ts_ms,
                                                          const std::vector<double>& bid,
                                                          const std::vector<double>& ask,
                                                          std::set<std::string>& consumed);

}  // namespace core::strategy
