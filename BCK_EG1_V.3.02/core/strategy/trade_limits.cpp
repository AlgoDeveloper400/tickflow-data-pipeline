#include "core/strategy/trade_limits.h"

#include "core/data/iso_calendar.h"

namespace core::strategy {

namespace {
WeeklyTradeBudget::WeekKey key_for(const std::string& symbol, std::chrono::year_month_day trade_date) {
    const auto iso = core::data::iso_week_of(trade_date);
    return {symbol, iso.year, iso.week};
}
}  // namespace

int WeeklyTradeBudget::filled_this_week(const std::string& symbol, std::chrono::year_month_day trade_date) const {
    const auto it = counts_.find(key_for(symbol, trade_date));
    return it != counts_.end() ? it->second : 0;
}

bool WeeklyTradeBudget::can_trade(const std::string& symbol, std::chrono::year_month_day trade_date,
                                   std::optional<int> weekly_limit) const {
    if (!weekly_limit.has_value()) {
        return true;
    }
    return filled_this_week(symbol, trade_date) < *weekly_limit;
}

void WeeklyTradeBudget::record_fill(const std::string& symbol, std::chrono::year_month_day trade_date) {
    ++counts_[key_for(symbol, trade_date)];
}

}  // namespace core::strategy
