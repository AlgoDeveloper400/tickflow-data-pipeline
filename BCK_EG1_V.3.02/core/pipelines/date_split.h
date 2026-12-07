// C++ port of core/pipelines/date_split.py (Python engine).
// Train/test date ranges from root config.json's walk_forward.train_ratio.
//
// Goes through core::strategy::load_signals (core/strategy/active_strategy.h),
// which dispatches to whichever strategy config.json's strategy_name names —
// not a hardcoded dependency on one concrete strategy. get_entry_signal_dates()
// from Python's date_split.py isn't ported separately: it's just the distinct
// dates from an unfiltered load_signals() call, computed inline here.
#pragma once

#include <chrono>
#include <optional>
#include <string>

namespace core::pipelines {

struct DateSplit {
    std::chrono::year_month_day train_start;
    std::chrono::year_month_day train_end;
    std::chrono::year_month_day test_start;
    std::chrono::year_month_day test_end;
    int train_days = 0;
    int test_days = 0;
    int total_days = 0;
};

// Splits symbol's unique actionable-signal dates by walk_forward.train_ratio
// (default 0.7). Returns std::nullopt if there are too few dates to split
// (matches Python's None return for train_size < 1, >= n, or test_size < 1).
std::optional<DateSplit> compute_date_split(const std::string& symbol);

}  // namespace core::pipelines
