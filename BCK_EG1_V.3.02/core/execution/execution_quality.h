// C++ port of core/execution/execution_quality.py (Python engine).
// Execution quality presets: fill slippage and tick delays (good / moderate / bad).
//
// The random jitter/delay draws use core::execution::NumpyRandomGenerator
// (see numpy_rng.h) — the same PCG64 algorithm NumPy's default_rng() uses —
// seeded per-trade from (trade_date, direction, leg) via a simple C++ hash
// (see trade_rng() in the .cpp). This is deterministic within the C++ engine
// (same inputs always reproduce the same jitter) but does NOT attempt to
// reproduce Python's hash((date, direction, leg)) seed derivation — that
// requires PYTHONHASHSEED to be pinned, which isn't set up in this project,
// and even the Python engine's own runs aren't reproducible without it.
#pragma once

#include <chrono>
#include <optional>
#include <string>

#include "nlohmann/json.hpp"

namespace core::execution {

// Adverse slippage (fraction of price) and optional tick delays per fill.
struct ExecutionProfile {
    std::string name;
    double entry_slippage_pct = 0.0;
    double exit_slippage_pct = 0.0;
    double entry_slippage_jitter = 0.0;
    double exit_slippage_jitter = 0.0;
    int entry_delay_ticks_max = 0;
    int exit_delay_ticks_max = 0;
};

// Normalizes an execution-quality string (case/whitespace-insensitive,
// resolves aliases like "excellent"->"good"). Throws std::invalid_argument
// if it doesn't resolve to "good", "moderate", or "bad".
std::string normalize_quality(const std::string& value);

const ExecutionProfile& get_execution_profile(const std::string& quality);

// Reads execution_quality from the root config's "trading" section. Falls
// back to "moderate" if the key is absent.
const ExecutionProfile& resolve_execution_profile(const nlohmann::json& trading_cfg);

// Number of extra ticks (0..profile.entry/exit_delay_ticks_max) to delay a
// fill by, deterministic given (profile, trade_date, direction) — bit-exact
// match to the Python engine's sampling, given PYTHONHASHSEED=0.
int sample_entry_delay_ticks(const ExecutionProfile& profile,
                              std::chrono::year_month_day trade_date,
                              const std::string& direction);
int sample_exit_delay_ticks(const ExecutionProfile& profile,
                             std::chrono::year_month_day trade_date,
                             const std::string& direction);

// Moves a fill price against the trader (worse buy = higher, worse sell =
// lower) by the profile's slippage fraction (+ jitter, if configured).
double apply_price_slippage(double price,
                             const std::string& direction,
                             const ExecutionProfile& profile,
                             bool is_entry,
                             std::chrono::year_month_day trade_date);

// base_idx + delay, or std::nullopt if that would run past the end of the
// day's tick array.
std::optional<int> shift_index_with_delay(int base_idx, int delay, int length);

}  // namespace core::execution
