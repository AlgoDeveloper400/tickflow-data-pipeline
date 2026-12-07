#include "core/data/price_lookup.h"

#include <algorithm>
#include <stdexcept>

#include "core/data/data_loader.h"

namespace core::data {

namespace {

// Parses "HH:MM:SS" (optionally "HH:MM:SS.mmm") and combines it with `date`
// into milliseconds since Unix epoch, on the same scale as Tick::ts_ms.
// Deliberately the same parsing rules as order_fills.cpp's private
// combine_date_time_ms() (this engine's clock strings are always its own
// "HH:MM:SS[.mmm]" output), but that helper isn't exported, so this is its
// own copy rather than a cross-module dependency for one small function.
int64_t combine_date_time_ms(std::chrono::year_month_day date, const std::string& clock) {
    if (clock.size() < 8 || clock[2] != ':' || clock[5] != ':') {
        throw std::invalid_argument("price_at_or_after: expected HH:MM:SS, got '" + clock + "'");
    }
    const int hh = std::stoi(clock.substr(0, 2));
    const int mm = std::stoi(clock.substr(3, 2));
    const int ss = std::stoi(clock.substr(6, 2));
    int ms = 0;
    if (clock.size() > 9 && clock[8] == '.') {
        std::string frac = clock.substr(9);
        frac.resize(3, '0');
        ms = std::stoi(frac.substr(0, 3));
    }
    const int64_t day_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::sys_days{date}.time_since_epoch())
            .count();
    return day_ms + ((static_cast<int64_t>(hh) * 3600 + mm * 60 + ss) * 1000) + ms;
}

}  // namespace

std::optional<double> price_at_or_after(const std::string& symbol, std::chrono::year_month_day date,
                                         const std::string& clock_time_hhmmss) {
    const auto ticks = get_day_ticks(symbol, date);
    if (ticks.empty()) {
        return std::nullopt;
    }
    const int64_t target_ms = combine_date_time_ms(date, clock_time_hhmmss);
    const auto it = std::lower_bound(ticks.begin(), ticks.end(), target_ms,
                                      [](const Tick& t, int64_t ms) { return t.ts_ms < ms; });
    if (it == ticks.end()) {
        return std::nullopt;
    }
    return (it->bid + it->ask) / 2.0;
}

}  // namespace core::data
