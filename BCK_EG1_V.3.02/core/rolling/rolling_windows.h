// C++ port of core/rolling/rolling_windows.py (Python engine).
// Rolling window schedules by signal count (entry signal dates), sized into
// ~equal chunks and paired into backtest / walk-forward windows.
//
// NOT ported: iter_rolling_backtest_windows_by_signals() and
// iter_rolling_walk_forward_windows_by_signals() — confirmed dead code in
// the Python source (never called anywhere outside their own definitions;
// only iter_*_by_chunks() are actually used by rolling_pipeline.py).
//
// WalkForwardWindow also drops Python's calendar_train_start/calendar_train_end/
// calendar_test_start/calendar_test_end fields — confirmed always identical
// to train_start/train_end/test_start/test_end respectively (that's exactly
// how _append_wf_window constructs them) and never read anywhere outside
// their own definition either.
#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace core::rolling {

struct BacktestWindow {
    int window_id = 0;
    std::chrono::year_month_day calendar_start;
    std::chrono::year_month_day calendar_end;
    std::chrono::year_month_day signal_start;
    std::chrono::year_month_day signal_end;
    int signal_days = 0;
};

struct WalkForwardWindow {
    int window_id = 0;
    std::chrono::year_month_day train_start;
    std::chrono::year_month_day train_end;
    std::chrono::year_month_day test_start;
    std::chrono::year_month_day test_end;
    int train_signal_days = 0;
    int test_signal_days = 0;
    bool anchored = false;
};

struct WindowPlanSizes {
    int total_signals = 0;
    int window_count = 0;
    int window_unit = 0;
    int window_min = 0;
    int window_max = 0;
    std::vector<int> window_chunks;
    int wf_train = 0;
    int wf_oos = 0;
    double backtest_ratio = 0.0;
    double walk_forward_ratio = 0.0;
    // validation.shift_signals as configured / as actually used (capped to the
    // window length -- a bigger shift would skip signals). 0 = not set.
    int shift_requested = 0;
    int shift_effective = 0;
};

// validation.shift_enabled (on/off) + validation.shift_signals: how many
// signals the NEXT rolling window starts after the previous window's start.
// std::nullopt (shift_enabled false/absent, or shift_signals null/absent/<1) =
// windows sit back to back with no overlap, exactly the pre-shift behavior. When on,
// every window keeps the planned window length and consecutive windows overlap
// by (window length - shift) signals; a shift larger than the window length is
// capped to it (tiling, no gaps). If the last stride doesn't land on the final
// signal, one extra full-length window ending on it is added, so all windows
// have the same length and the newest signals are never left out.
std::optional<int> resolve_shift_signals(const nlohmann::json& params);

// params is the "rolling_backtest" or "rolling_walk_forward" config.json
// section (only "target_windows" is read from it here — see config.json's
// _comment fields for the others' meaning).

// Non-overlapping backtest windows chunked to ~100 signals each (or
// target_windows chunks if set). min_signal_days=3 enforced, matching Python.
std::vector<BacktestWindow> backtest_windows_for_symbol(const std::string& symbol, const nlohmann::json& params);

// One walk-forward fold per chunk (paired windows, no sliding overlap) —
// each chunk split backtest_ratio/walk_forward_ratio (from the "validation"
// config section) IS/OOS, min 3 train / 2 test signal days.
std::vector<WalkForwardWindow> walk_forward_windows_for_symbol(const std::string& symbol, const nlohmann::json& params);

// Resolved signal counts for logging (same chunk-planning rules as the
// window builders above, without actually building the window lists).
WindowPlanSizes resolved_window_sizes(const std::string& symbol, const nlohmann::json& params);

// The same three planners over an explicit list of distinct entry-signal dates
// (must be sorted ascending) instead of loading them for a symbol -- what the
// per-symbol versions above delegate to. Exists so window planning can be
// verified against known-answer dates without touching signal files.
std::vector<BacktestWindow> backtest_windows_from_dates(const std::vector<std::chrono::year_month_day>& dates,
                                                         const nlohmann::json& params);
std::vector<WalkForwardWindow> walk_forward_windows_from_dates(const std::vector<std::chrono::year_month_day>& dates,
                                                                const nlohmann::json& params);
WindowPlanSizes resolved_window_sizes_from_dates(const std::vector<std::chrono::year_month_day>& dates,
                                                  const nlohmann::json& params);

}  // namespace core::rolling
