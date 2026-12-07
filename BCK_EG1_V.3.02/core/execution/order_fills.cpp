#include "core/execution/order_fills.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace core::execution {

namespace {

// --- small helpers -------------------------------------------------------

std::string normalize_order_type(const std::string& rule_type) {
    std::string key = rule_type;
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (key == "stop" || key == "stop_market" || key == "stop_order") {
        return "stop";
    }
    if (key == "fixed_time") {
        return "market";
    }
    return key;
}

// Parses "HH:MM:SS" (optionally "HH:MM:SS.mmm") and combines it with
// trade_date into milliseconds since Unix epoch, on the same scale as
// core::data::Tick::ts_ms.
int64_t combine_date_time_ms(std::chrono::year_month_day trade_date, const std::string& clock) {
    int hh = 0, mm = 0, ss = 0, ms = 0;
    // Manual parse rather than a locale-dependent stream extraction — the
    // format is always the fixed "HH:MM:SS[.mmm]" produced by this engine's
    // own config/rule builders.
    if (clock.size() < 8 || clock[2] != ':' || clock[5] != ':') {
        throw std::invalid_argument("combine_date_time_ms: expected HH:MM:SS, got '" + clock + "'");
    }
    hh = std::stoi(clock.substr(0, 2));
    mm = std::stoi(clock.substr(3, 2));
    ss = std::stoi(clock.substr(6, 2));
    if (clock.size() > 9 && clock[8] == '.') {
        std::string frac = clock.substr(9);
        frac.resize(3, '0');  // pad/truncate to milliseconds
        ms = std::stoi(frac.substr(0, 3));
    }

    const int64_t day_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::sys_days{trade_date}.time_since_epoch())
            .count();
    return day_ms + ((static_cast<int64_t>(hh) * 3600 + mm * 60 + ss) * 1000) + ms;
}

// np.searchsorted(ts_ms, target, side="left")
int search_sorted_left(const std::vector<int64_t>& ts_ms, int64_t target) {
    return static_cast<int>(std::lower_bound(ts_ms.begin(), ts_ms.end(), target) - ts_ms.begin());
}

int start_index(const TickArrays& ticks, std::chrono::year_month_day trade_date, const std::string& start_time) {
    return search_sorted_left(ticks.ts_ms, combine_date_time_ms(trade_date, start_time));
}

int expire_end_exclusive(const TickArrays& ticks, std::optional<int64_t> expire_at_ms, int n_ticks) {
    if (!expire_at_ms.has_value()) {
        return n_ticks;
    }
    return search_sorted_left(ticks.ts_ms, *expire_at_ms);
}

// Delay (execution-profile sample, plus any minimum extra ticks) + slippage,
// same as Python's _fill_with_delay.
std::optional<FillResult> fill_with_delay(int trigger_idx,
                                           double raw_price,
                                           const std::string& direction,
                                           const ExecutionProfile& profile,
                                           std::chrono::year_month_day trade_date,
                                           int n_ticks,
                                           const TickArrays& ticks,
                                           bool is_entry,
                                           int min_extra_delay_ticks = 0,
                                           bool price_at_fill_tick = false,
                                           std::optional<int64_t> expire_at_ms = std::nullopt) {
    const int sampled_delay = is_entry ? sample_entry_delay_ticks(profile, trade_date, direction)
                                        : sample_exit_delay_ticks(profile, trade_date, direction);
    const int delay = std::max(min_extra_delay_ticks, sampled_delay);
    const auto fill_idx_opt = shift_index_with_delay(trigger_idx, delay, n_ticks);
    if (!fill_idx_opt.has_value()) {
        return std::nullopt;
    }
    const int fill_idx = *fill_idx_opt;

    if (price_at_fill_tick) {
        raw_price = (direction == "buy") ? ticks.ask[fill_idx] : ticks.bid[fill_idx];
    }
    if (expire_at_ms.has_value() && ticks.ts_ms[fill_idx] >= *expire_at_ms) {
        return std::nullopt;
    }

    const double price = apply_price_slippage(raw_price, direction, profile, is_entry, trade_date);
    return FillResult{price, fill_idx};
}

}  // namespace

TickArrays to_tick_arrays(const std::vector<core::data::Tick>& ticks) {
    TickArrays out;
    out.ts_ms.reserve(ticks.size());
    out.bid.reserve(ticks.size());
    out.ask.reserve(ticks.size());
    for (const auto& t : ticks) {
        out.ts_ms.push_back(t.ts_ms);
        out.bid.push_back(t.bid);
        out.ask.push_back(t.ask);
    }
    return out;
}

std::string close_direction(const std::string& position_direction) {
    return position_direction == "buy" ? "sell" : "buy";
}

std::optional<FillResult> match_market_order(int start_idx, const std::string& direction, const TickArrays& ticks,
                                              const ExecutionProfile& profile, std::chrono::year_month_day trade_date,
                                              bool is_entry, const OrderExecutionSettings* settings,
                                              std::optional<int64_t> expire_at_ms, std::optional<int> end_exclusive) {
    const int n_ticks = static_cast<int>(ticks.ts_ms.size());
    const int end = end_exclusive.value_or(n_ticks);
    if (start_idx >= end) {
        return std::nullopt;
    }
    const double raw = (direction == "buy") ? ticks.ask[start_idx] : ticks.bid[start_idx];
    const int min_delay = settings ? settings->stop_fill_min_delay_ticks : 0;
    return fill_with_delay(start_idx, raw, direction, profile, trade_date, n_ticks, ticks, is_entry, min_delay,
                            /*price_at_fill_tick=*/false, expire_at_ms);
}

std::optional<FillResult> match_stop_market_order(int start_idx, double stop_price, const std::string& direction,
                                                    const TickArrays& ticks, const ExecutionProfile& profile,
                                                    std::chrono::year_month_day trade_date, bool is_entry,
                                                    const OrderExecutionSettings* settings,
                                                    std::optional<int64_t> expire_at_ms,
                                                    std::optional<int> end_exclusive) {
    const int n_ticks = static_cast<int>(ticks.ts_ms.size());
    const int end = end_exclusive.value_or(n_ticks);
    if (start_idx >= end) {
        return std::nullopt;
    }

    int idx = -1;
    double raw = 0.0;
    if (direction == "buy") {
        for (int i = start_idx; i < end; ++i) {
            if (ticks.ask[i] >= stop_price) { idx = i; raw = ticks.ask[i]; break; }
        }
    } else {
        for (int i = start_idx; i < end; ++i) {
            if (ticks.bid[i] <= stop_price) { idx = i; raw = ticks.bid[i]; break; }
        }
    }
    if (idx == -1) {
        return std::nullopt;
    }

    const int min_delay = settings ? settings->stop_fill_min_delay_ticks : 0;
    return fill_with_delay(idx, raw, direction, profile, trade_date, n_ticks, ticks, is_entry, min_delay,
                            /*price_at_fill_tick=*/true, expire_at_ms);
}

std::optional<FillResult> match_limit_order(int start_idx, double limit_price, const std::string& direction,
                                             const TickArrays& ticks, const ExecutionProfile& profile,
                                             std::chrono::year_month_day trade_date, bool is_entry,
                                             const OrderExecutionSettings* settings,
                                             std::optional<int64_t> expire_at_ms, std::optional<int> end_exclusive) {
    const int n_ticks = static_cast<int>(ticks.ts_ms.size());
    const int end = end_exclusive.value_or(n_ticks);
    if (start_idx >= end) {
        return std::nullopt;
    }

    int idx = -1;
    double raw = 0.0;
    if (direction == "buy") {
        for (int i = start_idx; i < end; ++i) {
            if (ticks.ask[i] <= limit_price) { idx = i; raw = ticks.ask[i]; break; }
        }
    } else {
        for (int i = start_idx; i < end; ++i) {
            if (ticks.bid[i] >= limit_price) { idx = i; raw = ticks.bid[i]; break; }
        }
    }
    if (idx == -1) {
        return std::nullopt;
    }

    return fill_with_delay(idx, raw, direction, profile, trade_date, n_ticks, ticks, is_entry,
                            /*min_extra_delay_ticks=*/0, /*price_at_fill_tick=*/false, expire_at_ms);
}

std::optional<FillResult> match_stop_limit_order(int start_idx, double stop_price, double limit_price,
                                                   const std::string& direction, const TickArrays& ticks,
                                                   const ExecutionProfile& profile,
                                                   std::chrono::year_month_day trade_date, bool is_entry,
                                                   const OrderExecutionSettings* settings,
                                                   std::optional<int64_t> expire_at_ms,
                                                   std::optional<int> end_exclusive) {
    const int n_ticks = static_cast<int>(ticks.ts_ms.size());
    const int end = end_exclusive.value_or(n_ticks);
    if (start_idx >= end) {
        return std::nullopt;
    }

    if (settings && settings->reject_invalid_stop_limit) {
        if (direction == "buy" && limit_price < stop_price) return std::nullopt;
        if (direction == "sell" && limit_price > stop_price) return std::nullopt;
    }

    int idx = -1;
    double raw = 0.0;
    if (direction == "buy") {
        int arm_idx = -1;
        for (int i = start_idx; i < end; ++i) {
            if (ticks.ask[i] >= stop_price) { arm_idx = i; break; }
        }
        if (arm_idx == -1) return std::nullopt;
        for (int i = arm_idx; i < end; ++i) {
            if (ticks.ask[i] <= limit_price) { idx = i; raw = ticks.ask[i]; break; }
        }
    } else {
        int arm_idx = -1;
        for (int i = start_idx; i < end; ++i) {
            if (ticks.bid[i] <= stop_price) { arm_idx = i; break; }
        }
        if (arm_idx == -1) return std::nullopt;
        for (int i = arm_idx; i < end; ++i) {
            if (ticks.bid[i] >= limit_price) { idx = i; raw = ticks.bid[i]; break; }
        }
    }
    if (idx == -1) {
        return std::nullopt;
    }

    return fill_with_delay(idx, raw, direction, profile, trade_date, n_ticks, ticks, is_entry,
                            /*min_extra_delay_ticks=*/0, /*price_at_fill_tick=*/false, expire_at_ms);
}

std::optional<FillResult> match_window_extreme_order(const TickArrays& ticks, const std::string& direction,
                                                       const std::string& window_start, const std::string& window_end,
                                                       const ExecutionProfile& profile,
                                                       std::chrono::year_month_day trade_date, bool is_entry,
                                                       const OrderExecutionSettings* settings,
                                                       std::optional<int64_t> expire_at_ms) {
    const int64_t start_ms = combine_date_time_ms(trade_date, window_start);
    const int64_t end_ms = combine_date_time_ms(trade_date, window_end);

    // Inclusive on both ends, matching Python's (dt >= start_dt) & (dt <= end_dt).
    const int window_begin_idx = static_cast<int>(
        std::lower_bound(ticks.ts_ms.begin(), ticks.ts_ms.end(), start_ms) - ticks.ts_ms.begin());
    const int window_end_idx = static_cast<int>(
        std::upper_bound(ticks.ts_ms.begin(), ticks.ts_ms.end(), end_ms) - ticks.ts_ms.begin());
    if (window_begin_idx >= window_end_idx) {
        return std::nullopt;  // no ticks in the window
    }

    const int n_ticks = static_cast<int>(ticks.ts_ms.size());
    const int fill_start_idx = search_sorted_left(ticks.ts_ms, end_ms);
    const int end_exclusive = expire_end_exclusive(ticks, expire_at_ms, n_ticks);

    const double trigger = (direction == "buy")
                                ? *std::max_element(ticks.ask.begin() + window_begin_idx,
                                                     ticks.ask.begin() + window_end_idx)
                                : *std::min_element(ticks.bid.begin() + window_begin_idx,
                                                     ticks.bid.begin() + window_end_idx);

    return match_stop_market_order(fill_start_idx, trigger, direction, ticks, profile, trade_date, is_entry,
                                    settings, expire_at_ms, end_exclusive);
}

std::optional<FillResult> resolve_order_fill(const TickArrays& ticks, const std::string& direction,
                                              const OrderRule& rule, const ExecutionProfile& profile,
                                              std::chrono::year_month_day trade_date, bool is_entry,
                                              const OrderExecutionSettings* settings,
                                              std::optional<int64_t> expire_at_ms) {
    const std::string rule_type = normalize_order_type(rule.type);
    const int n_ticks = static_cast<int>(ticks.ts_ms.size());
    const int end = expire_end_exclusive(ticks, expire_at_ms, n_ticks);

    if (rule_type == "window_extreme") {
        if (!rule.window_start.has_value() || !rule.window_end.has_value()) {
            throw std::invalid_argument("resolve_order_fill: window_extreme order requires 'window_start' and 'window_end'");
        }
        return match_window_extreme_order(ticks, direction, *rule.window_start, *rule.window_end, profile,
                                           trade_date, is_entry, settings, expire_at_ms);
    }

    if (rule_type == "market") {
        const std::string& clock = rule.time.has_value() ? *rule.time : rule.start_time;
        const int idx = start_index(ticks, trade_date, clock);
        return match_market_order(idx, direction, ticks, profile, trade_date, is_entry, settings, expire_at_ms, end);
    }

    const int idx = start_index(ticks, trade_date, rule.start_time);

    if (rule_type == "stop") {
        if (!rule.price.has_value()) {
            throw std::invalid_argument("resolve_order_fill: stop order requires 'price'");
        }
        return match_stop_market_order(idx, *rule.price, direction, ticks, profile, trade_date, is_entry, settings,
                                        expire_at_ms, end);
    }
    if (rule_type == "limit") {
        if (!rule.price.has_value()) {
            throw std::invalid_argument("resolve_order_fill: limit order requires 'price'");
        }
        return match_limit_order(idx, *rule.price, direction, ticks, profile, trade_date, is_entry, settings,
                                  expire_at_ms, end);
    }
    if (rule_type == "stop_limit") {
        if (!rule.stop_price.has_value() || !rule.limit_price.has_value()) {
            throw std::invalid_argument("resolve_order_fill: stop_limit order requires 'stop_price' and 'limit_price'");
        }
        return match_stop_limit_order(idx, *rule.stop_price, *rule.limit_price, direction, ticks, profile,
                                       trade_date, is_entry, settings, expire_at_ms, end);
    }

    throw std::invalid_argument("resolve_order_fill: unknown order type '" + rule.type + "'");
}

std::optional<int> match_protective_stop_exit(int from_idx, int to_idx, double stop_price,
                                               const std::string& position_direction, const TickArrays& ticks) {
    if (from_idx >= to_idx) {
        return std::nullopt;
    }
    const int lo = from_idx + 1;
    const int hi = to_idx + 1;
    if (position_direction == "buy") {
        for (int i = lo; i < hi; ++i) {
            if (ticks.bid[i] <= stop_price) return i;
        }
    } else {
        for (int i = lo; i < hi; ++i) {
            if (ticks.ask[i] >= stop_price) return i;
        }
    }
    return std::nullopt;
}

}  // namespace core::execution
