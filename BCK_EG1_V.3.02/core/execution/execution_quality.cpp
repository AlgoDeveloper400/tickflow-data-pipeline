#include "core/execution/execution_quality.h"

#include <algorithm>
#include <cctype>
#include <functional>
#include <stdexcept>
#include <unordered_map>

#include "core/execution/numpy_rng.h"

namespace core::execution {

namespace {

std::string to_lower_trim(const std::string& value) {
    size_t start = value.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) {
        return "";
    }
    size_t end = value.find_last_not_of(" \t\n\r");
    std::string trimmed = value.substr(start, end - start + 1);
    std::transform(trimmed.begin(), trimmed.end(), trimmed.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return trimmed;
}

const std::unordered_map<std::string, std::string>& aliases() {
    static const std::unordered_map<std::string, std::string> map = {
        {"excellent", "good"}, {"low", "good"},   {"avg", "moderate"},   {"average", "moderate"},
        {"medium", "moderate"}, {"poor", "bad"},   {"high", "bad"},
    };
    return map;
}

const std::unordered_map<std::string, ExecutionProfile>& presets() {
    static const std::unordered_map<std::string, ExecutionProfile> map = {
        {"good",
         ExecutionProfile{
             "good",
             /*entry_slippage_pct=*/0.00005,
             /*exit_slippage_pct=*/0.00005,
             /*entry_slippage_jitter=*/0.0,
             /*exit_slippage_jitter=*/0.0,
             /*entry_delay_ticks_max=*/0,
             /*exit_delay_ticks_max=*/0,
         }},
        {"moderate",
         ExecutionProfile{
             "moderate",
             /*entry_slippage_pct=*/0.00025,
             /*exit_slippage_pct=*/0.00035,
             /*entry_slippage_jitter=*/0.00015,
             /*exit_slippage_jitter=*/0.0002,
             /*entry_delay_ticks_max=*/2,
             /*exit_delay_ticks_max=*/1,
         }},
        {"bad",
         ExecutionProfile{
             "bad",
             /*entry_slippage_pct=*/0.0015,
             /*exit_slippage_pct=*/0.0025,
             /*entry_slippage_jitter=*/0.0025,
             /*exit_slippage_jitter=*/0.0035,
             /*entry_delay_ticks_max=*/12,
             /*exit_delay_ticks_max=*/6,
         }},
    };
    return map;
}

// Deterministic per-trade seed: same (date, direction, leg) always reproduces
// the same jitter/delay within this engine. Not an attempt to match Python's
// hash() — see execution_quality.h for why.
uint64_t hash_combine(uint64_t seed, uint64_t value) {
    return seed ^ (value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
}

uint32_t trade_seed(std::chrono::year_month_day trade_date, const std::string& direction, const std::string& leg) {
    const auto day_ordinal = std::chrono::sys_days{trade_date}.time_since_epoch().count();
    uint64_t h = std::hash<int64_t>{}(day_ordinal);
    h = hash_combine(h, std::hash<std::string>{}(direction));
    h = hash_combine(h, std::hash<std::string>{}(leg));
    return static_cast<uint32_t>(h);
}

NumpyRandomGenerator trade_rng(std::chrono::year_month_day trade_date, const std::string& direction,
                                const std::string& leg) {
    return NumpyRandomGenerator(trade_seed(trade_date, direction, leg));
}

double adverse_fraction(const ExecutionProfile& profile, bool is_entry, std::chrono::year_month_day trade_date,
                         const std::string& direction) {
    const double base = is_entry ? profile.entry_slippage_pct : profile.exit_slippage_pct;
    const double jitter = is_entry ? profile.entry_slippage_jitter : profile.exit_slippage_jitter;
    if (jitter <= 0.0) {
        return base;
    }
    const std::string leg = is_entry ? "entry_slip" : "exit_slip";
    auto rng = trade_rng(trade_date, direction, leg);
    return base + rng.uniform(0.0, jitter);
}

}  // namespace

std::string normalize_quality(const std::string& value) {
    std::string key = to_lower_trim(value);
    if (auto it = aliases().find(key); it != aliases().end()) {
        key = it->second;
    }
    if (presets().find(key) == presets().end()) {
        throw std::invalid_argument("execution_quality must be one of [bad, good, moderate] — got '" + value + "'");
    }
    return key;
}

const ExecutionProfile& get_execution_profile(const std::string& quality) {
    return presets().at(normalize_quality(quality));
}

const ExecutionProfile& resolve_execution_profile(const nlohmann::json& trading_cfg) {
    if (trading_cfg.contains("execution_quality")) {
        return get_execution_profile(trading_cfg.at("execution_quality").get<std::string>());
    }
    return presets().at("moderate");
}

int sample_entry_delay_ticks(const ExecutionProfile& profile, std::chrono::year_month_day trade_date,
                              const std::string& direction) {
    if (profile.entry_delay_ticks_max <= 0) {
        return 0;
    }
    auto rng = trade_rng(trade_date, direction, "entry_delay");
    return static_cast<int>(rng.integers(static_cast<uint32_t>(profile.entry_delay_ticks_max) + 1u));
}

int sample_exit_delay_ticks(const ExecutionProfile& profile, std::chrono::year_month_day trade_date,
                             const std::string& direction) {
    if (profile.exit_delay_ticks_max <= 0) {
        return 0;
    }
    auto rng = trade_rng(trade_date, direction, "exit_delay");
    return static_cast<int>(rng.integers(static_cast<uint32_t>(profile.exit_delay_ticks_max) + 1u));
}

double apply_price_slippage(double price, const std::string& direction, const ExecutionProfile& profile,
                             bool is_entry, std::chrono::year_month_day trade_date) {
    const double slip = adverse_fraction(profile, is_entry, trade_date, direction);
    if (direction == "buy") {
        return is_entry ? price * (1.0 + slip) : price * (1.0 - slip);
    }
    return is_entry ? price * (1.0 - slip) : price * (1.0 + slip);
}

std::optional<int> shift_index_with_delay(int base_idx, int delay, int length) {
    const int idx = base_idx + delay;
    if (idx >= length) {
        return std::nullopt;
    }
    return idx;
}

}  // namespace core::execution
