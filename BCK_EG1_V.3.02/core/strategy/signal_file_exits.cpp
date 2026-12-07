#include "core/strategy/signal_file_exits.h"

#include <algorithm>
#include <chrono>

namespace core::strategy {

namespace {

// Parses "YYYY-MM-DDTHH:MM:SS" into milliseconds since Unix epoch.
int64_t parse_iso_datetime_ms(const std::string& iso) {
    using namespace std::chrono;
    const int y = std::stoi(iso.substr(0, 4));
    const unsigned mo = static_cast<unsigned>(std::stoi(iso.substr(5, 2)));
    const unsigned d = static_cast<unsigned>(std::stoi(iso.substr(8, 2)));
    const int hh = std::stoi(iso.substr(11, 2));
    const int mm = std::stoi(iso.substr(14, 2));
    const int ss = std::stoi(iso.substr(17, 2));

    const year_month_day ymd{year{y}, month{mo}, day{d}};
    const int64_t day_ms = duration_cast<milliseconds>(sys_days{ymd}.time_since_epoch()).count();
    return day_ms + (static_cast<int64_t>(hh) * 3600 + mm * 60 + ss) * 1000;
}

}  // namespace

std::optional<SignalFileExit> find_signal_file_exit_idx(const TradeSignal& signal, int entry_idx, int tick_idx,
                                                          const std::vector<int64_t>& ts_ms,
                                                          const std::vector<double>& bid,
                                                          const std::vector<double>& ask,
                                                          std::set<std::string>& consumed) {
    if (!signal.metadata.has_value() || signal.metadata->signal_exits.empty()) {
        return std::nullopt;
    }
    const auto& exits = signal.metadata->signal_exits;

    const int64_t entry_bar_ms = parse_iso_datetime_ms(signal.metadata->entry_datetime);
    const int64_t earliest_exit_look_ms = entry_bar_ms + static_cast<int64_t>(signal.metadata->exit_delay_hours) * 3600 * 1000;
    const int64_t current_ms = ts_ms[tick_idx];
    const int n = tick_idx + 1;

    for (const auto& [bar_time_str, trigger] : exits) {
        const int64_t bar_ms = parse_iso_datetime_ms(bar_time_str);
        if (bar_ms > current_ms) break;
        if (bar_ms < earliest_exit_look_ms) continue;
        if (consumed.contains(bar_time_str)) continue;

        int start_idx = static_cast<int>(std::lower_bound(ts_ms.begin(), ts_ms.begin() + n, bar_ms) - ts_ms.begin());
        start_idx = std::max(start_idx, entry_idx + 1);
        if (start_idx > tick_idx) continue;

        int hit_idx = -1;
        if (signal.direction == "buy") {
            for (int i = start_idx; i <= tick_idx; ++i) {
                if (bid[i] <= trigger) { hit_idx = i; break; }
            }
        } else {
            for (int i = start_idx; i <= tick_idx; ++i) {
                if (ask[i] >= trigger) { hit_idx = i; break; }
            }
        }
        if (hit_idx == -1) continue;

        consumed.insert(bar_time_str);
        return SignalFileExit{hit_idx, trigger};
    }
    return std::nullopt;
}

}  // namespace core::strategy
