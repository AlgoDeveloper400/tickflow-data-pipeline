// C++ port of core/news/news_module.py (Python engine).
// News-event blackout filter for backtests: loads economic-news events
// (partitioned by currency) and answers whether a timestamp falls inside a
// blackout window around a relevant event.
//
// Data layout (one parquet per currency): <news_root>/<CURRENCY>/<CURRENCY>.parquet
// Columns used: Date, Time, Currency, Impact, Event, IsHoliday.
//
// Scope: ports the lookup path the simulation engine actually uses
// (currencies_for_symbol, is_blocked, mask_blocked) plus the shared-instance
// helpers. NOT ported: block_end_at/any_blocked_between/blocked_intervals/
// next_block_start/blocking_events — debugging/introspection helpers from
// the Python module's CLI self-check, not used by the engine's hot path.
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace core::news {

class NewsFilter {
public:
    NewsFilter(std::filesystem::path news_root, double minutes_before, double minutes_after,
               std::vector<std::string> blocked_impacts,
               std::unordered_map<std::string, std::vector<std::string>> symbol_currency_map,
               double tz_shift_minutes, bool block_holidays);

    // Reads the "news" config section, with optional field overrides.
    static NewsFilter from_config();

    std::vector<std::string> available_currencies() const;
    std::vector<std::string> currencies_for_symbol(const std::string& symbol) const;

    bool is_blocked(int64_t timestamp_ms, const std::string& symbol) const;

    // Vectorized blackout test for many timestamps (ms since Unix epoch).
    std::vector<bool> mask_blocked(const std::vector<int64_t>& timestamps_ms, const std::string& symbol) const;

    // Warms the per-currency interval cache (mirrors Python's direct call to
    // _intervals_for_currency() used to pre-load the portfolio-mode path).
    void warm_currency_intervals(const std::string& currency) const;

private:
    std::filesystem::path news_root_;
    double minutes_before_;
    double minutes_after_;
    std::vector<std::string> blocked_impacts_;
    std::unordered_map<std::string, std::vector<std::string>> symbol_currency_map_;
    double tz_shift_minutes_;
    bool block_holidays_;
    std::unordered_set<std::string> available_;

    mutable std::unordered_map<std::string, std::pair<std::vector<int64_t>, std::vector<int64_t>>>
        currency_intervals_;
    mutable std::unordered_map<std::string, std::pair<std::vector<int64_t>, std::vector<int64_t>>>
        symbol_intervals_;

    const std::pair<std::vector<int64_t>, std::vector<int64_t>>& intervals_for_currency(
        const std::string& currency) const;
    const std::pair<std::vector<int64_t>, std::vector<int64_t>>& intervals_for_symbol(
        const std::string& symbol) const;
};

// Process-wide shared filter (loads USD/news parquet once when enabled).
// Returns nullptr if news.enabled is false in config.json.
NewsFilter* get_shared_news_filter();
void clear_shared_news_filter();

}  // namespace core::news
