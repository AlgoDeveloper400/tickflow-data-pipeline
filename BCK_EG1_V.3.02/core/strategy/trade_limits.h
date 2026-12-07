// C++ port of core/strategy/trade_limits.py (Python engine).
// Cross-day signal frequency limits (e.g. per ISO week).
#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <unordered_map>

namespace core::strategy {

// Tracks filled signals per symbol per ISO week (Mon-Sun). One signal = one count.
class WeeklyTradeBudget {
public:
    int filled_this_week(const std::string& symbol, std::chrono::year_month_day trade_date) const;

    // True if another signal may fill this ISO week. std::nullopt weekly_limit = unlimited.
    bool can_trade(const std::string& symbol, std::chrono::year_month_day trade_date,
                    std::optional<int> weekly_limit) const;

    void record_fill(const std::string& symbol, std::chrono::year_month_day trade_date);

    struct WeekKey {
        std::string symbol;
        int iso_year;
        unsigned iso_week;

        bool operator==(const WeekKey&) const = default;
    };
    struct WeekKeyHash {
        size_t operator()(const WeekKey& k) const {
            const size_t h1 = std::hash<std::string>{}(k.symbol);
            const size_t h2 = std::hash<int>{}(k.iso_year);
            const size_t h3 = std::hash<unsigned>{}(k.iso_week);
            return h1 ^ (h2 << 1) ^ (h3 << 2);
        }
    };

private:
    std::unordered_map<WeekKey, int, WeekKeyHash> counts_;
};

}  // namespace core::strategy
