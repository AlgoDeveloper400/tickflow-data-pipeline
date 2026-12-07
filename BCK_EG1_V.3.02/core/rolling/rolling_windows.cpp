#include "core/rolling/rolling_windows.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "core/strategy/active_strategy.h"

namespace core::rolling {

namespace {

using core::strategy::TradeSignal;

std::vector<std::chrono::year_month_day> unique_sorted_entry_dates(const std::string& symbol) {
    // Matches Python's get_entry_signal_dates(): distinct dates with an
    // actionable clean BUY/SELL signal. load_signals() already applies that
    // exact filter (see signal_provider.cpp), so the distinct dates from an
    // unfiltered call are exactly Python's entry_dates.
    std::set<std::chrono::year_month_day> dates;
    for (const auto& sig : core::strategy::load_signals(symbol)) {
        dates.insert(sig.date);
    }
    return {dates.begin(), dates.end()};
}

// Python's round() uses round-half-to-even ("banker's rounding"), unlike
// std::lround's round-half-away-from-zero — they disagree exactly on ties
// (x.5), which happens often enough here (window_size * 0.75, total / 100)
// to matter for exact parity. x is always >= 0 in this file's call sites.
int python_round_int(double x) {
    const double floor_x = std::floor(x);
    const double diff = x - floor_x;
    const int fi = static_cast<int>(floor_x);
    if (diff < 0.5) return fi;
    if (diff > 0.5) return fi + 1;
    return (fi % 2 == 0) ? fi : fi + 1;
}

std::optional<int> resolve_target_windows(const nlohmann::json& params) {
    if (!params.contains("target_windows") || params["target_windows"].is_null()) {
        return std::nullopt;
    }
    try {
        const int n = params["target_windows"].is_string() ? std::stoi(params["target_windows"].get<std::string>())
                                                             : params["target_windows"].get<int>();
        return n >= 1 ? std::optional<int>(n) : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

// Split total entry signals into ~equal chunks (~100 signals each). When
// total doesn't divide evenly, +1 signal is distributed across the first
// windows (e.g. 668 -> [96,96,96,95,95,95,95] — not a fixed size for every window).
std::vector<int> plan_window_chunks(int total, std::optional<int> target_windows) {
    if (total <= 12) {
        return {total};
    }
    int n_windows;
    if (target_windows.has_value() && *target_windows >= 1) {
        n_windows = std::min(*target_windows, total / 3);
        n_windows = std::max(1, n_windows);
    } else {
        n_windows = std::max(3, python_round_int(total / 100.0));
        n_windows = std::min(n_windows, total / 3);
    }
    const int base = total / n_windows;
    const int rem = total % n_windows;
    std::vector<int> chunks(rem, base + 1);
    chunks.insert(chunks.end(), n_windows - rem, base);
    return chunks;
}

std::vector<int> plan_chunks_for_symbol(int total, const nlohmann::json& params) {
    return plan_window_chunks(total, resolve_target_windows(params));
}

int nominal_window_unit(const std::vector<int>& chunks) { return chunks.empty() ? 0 : chunks.front(); }

struct Span {
    int start = 0;
    int len = 0;
};

// Where each window sits in the sorted signal list.
//  - No shift: the planned chunks back to back (identical to the original
//    `i += size` walk, so results don't change unless shift_signals is set).
//  - With shift: every window has the nominal (largest planned) length and the
//    next one starts `shift` signals later, capped at the window length so no
//    signal is ever skipped. If the last stride doesn't land exactly on the
//    final signal, one more full-length window is pulled back to END on it --
//    so every window has the same length, the newest signals are always
//    covered, and no partial/too-short window (which would be dropped by the
//    minimum-size rules) can leave the tail out.
std::vector<Span> plan_spans(int total, const nlohmann::json& params) {
    const auto chunks = plan_chunks_for_symbol(total, params);
    std::vector<Span> spans;
    const auto shift = resolve_shift_signals(params);
    if (!shift.has_value()) {
        int i = 0;
        for (int size : chunks) {
            if (i >= total) break;
            spans.push_back({i, std::min(size, total - i)});
            i += size;
        }
        return spans;
    }
    const int unit = nominal_window_unit(chunks);
    if (unit <= 0) return spans;
    const int step = std::max(1, std::min(*shift, unit));
    for (int start = 0; start + unit <= total; start += step) {
        spans.push_back({start, unit});
    }
    if (spans.empty() || spans.back().start + unit < total) {
        spans.push_back({std::max(0, total - unit), std::min(unit, total)});
    }
    return spans;
}

// backtest_ratio + walk_forward_ratio = 100% of each walk-forward window.
std::pair<double, double> resolve_window_ratios(const nlohmann::json& params) {
    const double bt = params.value("backtest_ratio", 0.75);
    const double wf = params.value("walk_forward_ratio", 0.25);
    const double total = bt + wf;
    if (total <= 0.0) return {0.75, 0.25};
    return {bt / total, wf / total};
}

// Split one window (100%) into IS + OOS signal counts.
std::pair<int, int> split_window(int window_size, double backtest_ratio) {
    int train = std::max(3, python_round_int(window_size * backtest_ratio));
    train = std::min(train, window_size - 2);
    const int test = window_size - train;
    return {train, std::max(2, test)};
}

}  // namespace

std::optional<int> resolve_shift_signals(const nlohmann::json& params) {
    if (!params.value("shift_enabled", false)) {
        return std::nullopt;
    }
    if (!params.contains("shift_signals") || params["shift_signals"].is_null()) {
        return std::nullopt;
    }
    try {
        const int n = params["shift_signals"].is_string() ? std::stoi(params["shift_signals"].get<std::string>())
                                                            : params["shift_signals"].get<int>();
        return n >= 1 ? std::optional<int>(n) : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

std::vector<BacktestWindow> backtest_windows_for_symbol(const std::string& symbol, const nlohmann::json& params) {
    return backtest_windows_from_dates(unique_sorted_entry_dates(symbol), params);
}

std::vector<BacktestWindow> backtest_windows_from_dates(const std::vector<std::chrono::year_month_day>& unique,
                                                         const nlohmann::json& params) {
    if (unique.empty()) return {};

    const int n = static_cast<int>(unique.size());
    constexpr int kMinSignalDays = 3;

    std::vector<BacktestWindow> windows;
    int wid = 0;
    for (const auto& span : plan_spans(n, params)) {
        const int i = span.start;
        const int chunk_end = i + span.len;
        if (span.len < kMinSignalDays) break;

        BacktestWindow w;
        w.window_id = wid;
        w.calendar_start = unique[i];
        w.calendar_end = unique[chunk_end - 1];
        w.signal_start = unique[i];
        w.signal_end = unique[chunk_end - 1];
        w.signal_days = span.len;
        windows.push_back(w);

        ++wid;
    }
    return windows;
}

std::vector<WalkForwardWindow> walk_forward_windows_for_symbol(const std::string& symbol,
                                                                const nlohmann::json& params) {
    return walk_forward_windows_from_dates(unique_sorted_entry_dates(symbol), params);
}

std::vector<WalkForwardWindow> walk_forward_windows_from_dates(const std::vector<std::chrono::year_month_day>& unique,
                                                                const nlohmann::json& params) {
    if (unique.empty()) return {};

    const auto [bt_r, wf_r] = resolve_window_ratios(params);
    const int n = static_cast<int>(unique.size());
    constexpr int kMinTrainDays = 3;
    constexpr int kMinTestDays = 2;

    std::vector<WalkForwardWindow> windows;
    int wid = 0;
    for (const auto& span : plan_spans(n, params)) {
        const int i = span.start;
        const int chunk_end = i + span.len;
        const int chunk_len = span.len;
        if (chunk_len < kMinTrainDays + kMinTestDays) break;

        const auto [train_n, test_n] = split_window(chunk_len, bt_r);
        const int train_end = i + train_n;
        const int test_end = std::min(train_end + test_n, chunk_end);

        if (train_n >= kMinTrainDays && (test_end - train_end) >= kMinTestDays) {
            WalkForwardWindow w;
            w.window_id = wid;
            w.train_start = unique[i];
            w.train_end = unique[train_end - 1];
            w.test_start = unique[train_end];
            w.test_end = unique[test_end - 1];
            w.train_signal_days = train_n;
            w.test_signal_days = test_end - train_end;
            w.anchored = false;
            windows.push_back(w);
            ++wid;
        }
    }
    return windows;
}

WindowPlanSizes resolved_window_sizes(const std::string& symbol, const nlohmann::json& params) {
    return resolved_window_sizes_from_dates(unique_sorted_entry_dates(symbol), params);
}

WindowPlanSizes resolved_window_sizes_from_dates(const std::vector<std::chrono::year_month_day>& dates,
                                                  const nlohmann::json& params) {
    WindowPlanSizes sizes;
    const int total = static_cast<int>(dates.size());
    sizes.total_signals = total;
    if (total == 0) {
        return sizes;
    }

    const auto chunks = plan_chunks_for_symbol(total, params);
    const int unit = nominal_window_unit(chunks);
    const auto [bt_r, wf_r] = resolve_window_ratios(params);
    const auto [train, test] = split_window(unit, bt_r);

    // With a shift the real window lengths come from the sliding plan, not the
    // back-to-back chunks (which still define the nominal window length above).
    std::vector<int> lengths = chunks;
    if (const auto shift = resolve_shift_signals(params); shift.has_value()) {
        lengths.clear();
        for (const auto& span : plan_spans(total, params)) lengths.push_back(span.len);
        sizes.shift_requested = *shift;
        sizes.shift_effective = std::max(1, std::min(*shift, unit));
    }

    sizes.window_count = static_cast<int>(lengths.size());
    sizes.window_unit = unit;
    sizes.window_min = *std::min_element(lengths.begin(), lengths.end());
    sizes.window_max = *std::max_element(lengths.begin(), lengths.end());
    sizes.window_chunks = lengths;
    sizes.wf_train = train;
    sizes.wf_oos = test;
    sizes.backtest_ratio = bt_r;
    sizes.walk_forward_ratio = wf_r;
    return sizes;
}

}  // namespace core::rolling
