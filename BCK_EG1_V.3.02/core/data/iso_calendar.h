// ISO-8601 week calculation, shared by anything that needs to key data by
// ISO calendar week (tick file partitioning in data_loader, weekly trade
// budgets in core::strategy, etc).
#pragma once

#include <chrono>

namespace core::data {

struct IsoWeek {
    int year;
    unsigned week;

    bool operator==(const IsoWeek&) const = default;
};

// The ISO week/year of a date is the week/year of the Thursday in that
// date's Mon-Sun week (standard ISO-8601 algorithm).
IsoWeek iso_week_of(std::chrono::year_month_day ymd);

}  // namespace core::data
