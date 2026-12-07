// Small helper on top of get_day_ticks() (see data_loader.h): resolve a
// symbol/date/clock-time to a market price. Built for core/strategy/coin_flip.cpp
// (needs "the market price at this signal's own entry_time" as the mirror
// anchor when a coin-flipped direction needs its entry price re-mirrored),
// but kept general since nothing like this existed anywhere in the engine
// before -- the closest thing (order_fills.cpp's tick-index lookup) is
// file-local/private to that translation unit.
#pragma once

#include <chrono>
#include <optional>
#include <string>

namespace core::data {

// Mid price ((bid+ask)/2) of the first tick at or after `clock_time_hhmmss`
// ("HH:MM:SS", optionally ".mmm") on `date`, for `symbol`. std::nullopt if
// that day has no ticks at/after that time (e.g. a data gap or the last
// tick of the day is earlier than the requested time) -- callers should
// treat that as "can't resolve this one, skip it" rather than guess.
std::optional<double> price_at_or_after(const std::string& symbol, std::chrono::year_month_day date,
                                         const std::string& clock_time_hhmmss);

}  // namespace core::data
