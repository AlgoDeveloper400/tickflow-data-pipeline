#include "core/pipelines/date_split.h"

#include <algorithm>
#include <set>

#include "core/config/config_loader.h"
#include "core/strategy/active_strategy.h"

namespace core::pipelines {

std::optional<DateSplit> compute_date_split(const std::string& symbol) {
    const auto& wf = core::config::get_walk_forward_params();
    const double train_ratio = wf.value("train_ratio", 0.7);

    std::set<std::chrono::year_month_day> unique_dates;
    for (const auto& sig : core::strategy::load_signals(symbol)) {
        unique_dates.insert(sig.date);
    }
    if (unique_dates.empty()) {
        return std::nullopt;
    }

    const std::vector<std::chrono::year_month_day> dates(unique_dates.begin(), unique_dates.end());
    const int n = static_cast<int>(dates.size());
    const int train_size = static_cast<int>(n * train_ratio);
    if (train_size >= n || train_size < 1) {
        return std::nullopt;
    }

    const int test_size = n - train_size;
    if (test_size < 1) {
        return std::nullopt;
    }

    DateSplit split;
    split.train_start = dates.front();
    split.train_end = dates[train_size - 1];
    split.test_start = dates[train_size];
    split.test_end = dates.back();
    split.train_days = train_size;
    split.test_days = test_size;
    split.total_days = n;
    return split;
}

}  // namespace core::pipelines
