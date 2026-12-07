// Rolling-window planning check (core/rolling/rolling_windows + the combined-file
// de-duplication in core/rolling/rolling_output).
//
// Runs on SYNTHETIC signal dates (one date per day, so signal index i is the
// date start+i) through the *_from_dates planners, so the expected windows are
// hand-derivable and don't depend on any signal file or config. Known answers:
//  - 668 signals, no target: ~100/window -> 7 windows [96,96,96,95,95,95,95]
//  - 148 signals, target 5 -> [30,30,30,29,29]; walk-forward splits use
//    round-half-to-even like Python (30*0.75=22.5 -> 22, not 23)
//  - shift cases: windows keep the planned length, start `shift` apart, and the
//    last one is pulled back to end on the final signal (no signal left out)
// plus invariants over a grid of (total, target, shift), and a hand-built
// table for the combined-file de-duplication.
#include <algorithm>
#include <chrono>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "core/rolling/rolling_output.h"
#include "core/rolling/rolling_windows.h"
#include "nlohmann/json.hpp"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

namespace {

using core::rolling::BacktestWindow;
using core::rolling::WalkForwardWindow;
using nlohmann::json;
using testutil::ymd;

const std::chrono::sys_days kStart = std::chrono::sys_days{ymd(2020, 1, 1)};

std::vector<std::chrono::year_month_day> make_dates(int n) {
    std::vector<std::chrono::year_month_day> out;
    for (int i = 0; i < n; ++i) out.push_back(std::chrono::year_month_day{kStart + std::chrono::days{i}});
    return out;
}

int idx_of(std::chrono::year_month_day d) { return (std::chrono::sys_days{d} - kStart).count(); }

using Extra = std::initializer_list<std::pair<const char*, json>>;

json params(Extra extra = {}) {
    json p = json::object();
    p["backtest_ratio"] = 0.75;
    p["walk_forward_ratio"] = 0.25;
    for (const auto& [k, v] : extra) p[k] = v;
    return p;
}

std::vector<int> lens(const std::vector<BacktestWindow>& w) {
    std::vector<int> out;
    for (const auto& x : w) out.push_back(x.signal_days);
    return out;
}
std::vector<int> starts(const std::vector<BacktestWindow>& w) {
    std::vector<int> out;
    for (const auto& x : w) out.push_back(idx_of(x.signal_start));
    return out;
}

}  // namespace

int rolling_window_planning_regression_check() {
    testutil::Suite t("rolling_windows", "rolling window planning + shift + combined de-dup");

    // ---- back-to-back (no shift): known answers ----
    {
        const auto dates = make_dates(668);
        const auto sizes = core::rolling::resolved_window_sizes_from_dates(dates, params());
        t.eq(sizes.window_count, 7, "668 signals: window count");
        t.check(sizes.window_chunks == std::vector<int>({96, 96, 96, 95, 95, 95, 95}), "668 signals: chunks 96,96,96,95,95,95,95");
        t.eq(sizes.window_unit, 96, "668 signals: window unit");
        t.eq(sizes.shift_requested, 0, "no shift: shift_requested 0");
        const auto bt = core::rolling::backtest_windows_from_dates(dates, params());
        t.check(starts(bt) == std::vector<int>({0, 96, 192, 288, 383, 478, 573}), "668 signals: back-to-back starts");
    }
    {
        const auto dates = make_dates(148);
        const json p = params({{"target_windows", 5}});
        const auto bt = core::rolling::backtest_windows_from_dates(dates, p);
        const auto wf = core::rolling::walk_forward_windows_from_dates(dates, p);
        t.check(lens(bt) == std::vector<int>({30, 30, 30, 29, 29}), "148/target5: backtest lengths");
        t.check(starts(bt) == std::vector<int>({0, 30, 60, 90, 119}), "148/target5: backtest starts tile with no gaps");
        t.eq(wf.size(), size_t{5}, "148/target5: 5 walk-forward windows");
        const int train[] = {22, 22, 22, 22, 22}, test[] = {8, 8, 8, 7, 7};
        for (size_t i = 0; i < wf.size() && i < 5; ++i) {
            t.eq(wf[i].train_signal_days, train[i], "148/target5 wf[" + std::to_string(i) + "] train (half-even 22.5->22)");
            t.eq(wf[i].test_signal_days, test[i], "148/target5 wf[" + std::to_string(i) + "] test");
            t.eq(idx_of(wf[i].test_start), idx_of(wf[i].train_end) + 1, "wf test starts right after train ends");
        }
        t.eq(idx_of(wf[0].train_end), 21, "wf[0] train ends at signal 21");
        t.eq(idx_of(wf[0].test_end), 29, "wf[0] test ends at signal 29 (last signal of its window)");
        const auto sizes = core::rolling::resolved_window_sizes_from_dates(dates, p);
        t.eq(sizes.wf_train, 22, "sizes: wf_train");
        t.eq(sizes.wf_oos, 8, "sizes: wf_oos");
        t.eq(sizes.window_min, 29, "sizes: window_min");
        t.eq(sizes.window_max, 30, "sizes: window_max");
    }
    {
        const auto dates = make_dates(220);
        const json p = params({{"target_windows", 5}});
        const auto bt = core::rolling::backtest_windows_from_dates(dates, p);
        const auto wf = core::rolling::walk_forward_windows_from_dates(dates, p);
        t.check(lens(bt) == std::vector<int>({44, 44, 44, 44, 44}), "220/target5: 44 each");
        t.eq(wf.size(), size_t{5}, "220/target5: 5 wf windows");
        if (!wf.empty()) {
            t.eq(wf[0].train_signal_days, 33, "220/target5: train 33");
            t.eq(wf[0].test_signal_days, 11, "220/target5: test 11");
        }
    }
    {  // banker's rounding on the IS split: 38 * 0.75 = 28.5 -> 28 (half-to-even), NOT 29
        const auto wf = core::rolling::walk_forward_windows_from_dates(make_dates(38), params({{"target_windows", 1}}));
        t.eq(wf.size(), size_t{1}, "38/target1: one window");
        if (!wf.empty()) {
            t.eq(wf[0].train_signal_days, 28, "38 * 0.75 = 28.5 rounds half-to-even to 28");
            t.eq(wf[0].test_signal_days, 10, "38: test 10");
        }
    }
    {  // small totals
        t.check(lens(core::rolling::backtest_windows_from_dates(make_dates(12), params())) == std::vector<int>({12}), "12 signals: one window");
        t.check(lens(core::rolling::backtest_windows_from_dates(make_dates(4), params())) == std::vector<int>({4}), "4 signals: one window");
        t.eq(core::rolling::walk_forward_windows_from_dates(make_dates(4), params()).size(), size_t{0}, "4 signals: too short for walk-forward (< 3 train + 2 test)");
        t.eq(core::rolling::backtest_windows_from_dates(make_dates(2), params()).size(), size_t{0}, "2 signals: below the 3-signal minimum");
        t.eq(core::rolling::backtest_windows_from_dates({}, params()).size(), size_t{0}, "no signals: no windows");
        // 16 signals, target 5 -> chunks [4,3,3,3,3]: 5 backtest windows, but the FIRST chunk (4) is
        // too short for walk-forward (needs 5) and the planner stops there, so none.
        const json p = params({{"target_windows", 5}});
        t.check(lens(core::rolling::backtest_windows_from_dates(make_dates(16), p)) == std::vector<int>({4, 3, 3, 3, 3}), "16/target5: backtest [4,3,3,3,3]");
        t.eq(core::rolling::walk_forward_windows_from_dates(make_dates(16), p).size(), size_t{0}, "16/target5: walk-forward stops at the first too-short chunk");
    }

    // ---- shift on ----
    {
        const auto dates = make_dates(148);
        const json p = params({{"target_windows", 5}, {"shift_enabled", true}, {"shift_signals", 10}});
        const auto bt = core::rolling::backtest_windows_from_dates(dates, p);
        const auto wf = core::rolling::walk_forward_windows_from_dates(dates, p);
        t.eq(bt.size(), size_t{13}, "shift 10: 13 windows");
        t.check(starts(bt) == std::vector<int>({0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 118}),
                "shift 10: starts every 10, last pulled back to end on the final signal");
        bool all30 = true;
        for (const auto& w : bt) all30 = all30 && w.signal_days == 30;
        t.check(all30, "shift 10: every window has the full planned length (30)");
        t.eq(idx_of(bt.back().signal_end), 147, "shift 10: last window ends on the last signal");
        t.eq(wf.size(), size_t{13}, "shift 10: 13 walk-forward windows (same starts)");
        for (size_t i = 0; i < wf.size(); ++i) {
            t.eq(idx_of(wf[i].train_start), idx_of(bt[i].signal_start), "wf window " + std::to_string(i) + " starts with its backtest window");
            t.eq(wf[i].train_signal_days + wf[i].test_signal_days, 30, "wf window " + std::to_string(i) + " train+test = window length");
        }
        // OOS slices are 8 long; with shift 10 they don't overlap (except the pulled-back last one).
        t.eq(idx_of(wf[0].test_start), 22, "wf[0] OOS starts at 22");
        t.eq(idx_of(wf[1].test_start), 32, "wf[1] OOS starts 10 later");
        const auto sizes = core::rolling::resolved_window_sizes_from_dates(dates, p);
        t.eq(sizes.window_count, 13, "sizes: window_count 13");
        t.eq(sizes.shift_requested, 10, "sizes: shift_requested");
        t.eq(sizes.shift_effective, 10, "sizes: shift_effective");
        t.eq(sizes.window_unit, 30, "sizes: window_unit 30");
    }
    {  // shift larger than the window is capped (tiling, no gaps); tail covered by a pulled-back window
        const auto dates = make_dates(122);
        const json p = params({{"target_windows", 5}, {"shift_enabled", true}, {"shift_signals", 100}});
        const auto bt = core::rolling::backtest_windows_from_dates(dates, p);
        const auto sizes = core::rolling::resolved_window_sizes_from_dates(dates, p);
        t.eq(sizes.window_unit, 25, "122/target5: unit 25");
        t.eq(sizes.shift_requested, 100, "oversized shift: requested 100");
        t.eq(sizes.shift_effective, 25, "oversized shift: capped to the window length");
        t.check(starts(bt) == std::vector<int>({0, 25, 50, 75, 97}), "oversized shift: tiles 0,25,50,75 then last pulled back to 97");
        t.eq(idx_of(bt.back().signal_end), 121, "oversized shift: newest signal (121) is covered, unlike a naive tail drop");
    }
    {  // shift 1: maximal overlap
        const auto bt = core::rolling::backtest_windows_from_dates(make_dates(20), params({{"target_windows", 2}, {"shift_enabled", true}, {"shift_signals", 1}}));
        t.eq(bt.size(), size_t{11}, "20 signals, window 10, shift 1: 11 windows");
        t.eq(idx_of(bt.front().signal_start), 0, "shift 1: first window starts at 0");
        t.eq(idx_of(bt.back().signal_end), 19, "shift 1: last window ends at 19");
    }
    {  // off / invalid shift settings all fall back to the plain back-to-back plan
        const auto dates = make_dates(148);
        const auto legacy = lens(core::rolling::backtest_windows_from_dates(dates, params({{"target_windows", 5}})));
        const std::vector<std::vector<std::pair<const char*, json>>> bad = {
            {{"shift_enabled", false}, {"shift_signals", 10}},   // toggle off
            {{"shift_enabled", true}},                            // enabled, no shift value
            {{"shift_enabled", true}, {"shift_signals", json(nullptr)}},
            {{"shift_enabled", true}, {"shift_signals", 0}},
            {{"shift_enabled", true}, {"shift_signals", -3}},
            {{"shift_signals", 10}},                              // toggle absent
        };
        int i = 0;
        for (const auto& extra : bad) {
            json p = params({{"target_windows", 5}});
            for (const auto& [k, v] : extra) p[k] = v;
            t.check(lens(core::rolling::backtest_windows_from_dates(dates, p)) == legacy, "shift setting #" + std::to_string(i) + " ignored -> legacy plan");
            t.check(!core::rolling::resolve_shift_signals(p).has_value(), "shift setting #" + std::to_string(i) + " resolves to nullopt");
            ++i;
        }
        json as_string = params({{"shift_enabled", true}, {"shift_signals", "10"}});
        t.check(core::rolling::resolve_shift_signals(as_string) == std::optional<int>(10), "shift given as a string \"10\" is accepted");
    }

    // ---- invariants over a grid of (total, target, shift) ----
    {
        int cases = 0;
        bool ok = true;
        std::string first_bad;
        for (int total : {13, 20, 31, 50, 61, 99, 122, 148, 220}) {
            for (int target : {0, 2, 3, 5}) {
                for (int shift : {1, 2, 3, 5, 7, 10, 25, 200}) {
                    json p = params({{"shift_enabled", true}, {"shift_signals", shift}});
                    if (target > 0) p["target_windows"] = target;
                    const auto dates = make_dates(total);
                    const auto bt = core::rolling::backtest_windows_from_dates(dates, p);
                    const auto sizes = core::rolling::resolved_window_sizes_from_dates(dates, p);
                    const int unit = sizes.window_unit;
                    const int step = std::max(1, std::min(shift, unit));
                    ++cases;
                    bool good = !bt.empty() && sizes.window_count == static_cast<int>(bt.size());
                    for (size_t i = 0; good && i < bt.size(); ++i) {
                        good = bt[i].signal_days == unit && idx_of(bt[i].signal_end) - idx_of(bt[i].signal_start) + 1 == unit;
                        if (good && i > 0) {
                            const int d = idx_of(bt[i].signal_start) - idx_of(bt[i - 1].signal_start);
                            good = d >= 1 && d <= step;  // strictly forward, never a gap
                            good = good && (i + 1 == bt.size() || d == step);  // only the final window may be pulled back
                        }
                    }
                    good = good && idx_of(bt.front().signal_start) == 0 && idx_of(bt.back().signal_end) == total - 1;
                    if (!good && ok) {
                        ok = false;
                        first_bad = "total=" + std::to_string(total) + " target=" + std::to_string(target) + " shift=" + std::to_string(shift);
                    }
                }
            }
        }
        t.check(ok, "grid invariants (full-length windows, forward stride <= shift, first=0, last ends on final signal); first failure: " + first_bad);
        t.check(cases == 9 * 4 * 8, "grid ran all " + std::to_string(9 * 4 * 8) + " cases");
    }
    {  // legacy invariants on the same grid: back-to-back, no overlap, no gap, every signal covered
        bool ok = true;
        for (int total : {13, 20, 31, 50, 61, 99, 122, 148, 220, 668}) {
            for (int target : {0, 2, 3, 5}) {
                json p = params();
                if (target > 0) p["target_windows"] = target;
                const auto bt = core::rolling::backtest_windows_from_dates(make_dates(total), p);
                int expect_start = 0;
                for (const auto& w : bt) {
                    ok = ok && idx_of(w.signal_start) == expect_start;
                    expect_start = idx_of(w.signal_end) + 1;
                }
                ok = ok && expect_start == total;
            }
        }
        t.check(ok, "no shift: windows tile exactly (no gap, no overlap) and cover every signal");
    }

    // ---- combined-file de-duplication ----
    {
        using core::data::Cell;
        using core::data::ColumnType;
        core::data::Table table;
        table.columns = {{"window_id", ColumnType::BigInt}, {"symbol", ColumnType::Varchar}, {"date", ColumnType::Varchar},
                         {"entry_time", ColumnType::Varchar}, {"direction", ColumnType::Varchar}, {"pnl", ColumnType::Double}};
        const auto row = [](int64_t w, const char* sym, const char* date, const char* time, const char* dir, double pnl) {
            return std::vector<Cell>{Cell{w}, Cell{std::string(sym)}, Cell{std::string(date)}, Cell{std::string(time)}, Cell{std::string(dir)}, Cell{pnl}};
        };
        table.rows = {
            row(0, "X", "2024-01-02", "09:00:00", "buy", 1.0),   // kept (first)
            row(0, "X", "2024-01-02", "09:00:00", "buy", 2.0),   // same window, same key -> both kept
            row(1, "X", "2024-01-02", "09:00:00", "buy", 3.0),   // later window copy -> dropped
            row(1, "X", "2024-01-03", "09:00:00", "buy", 4.0),   // new trade -> kept
            row(2, "X", "2024-01-02", "09:00:00", "sell", 5.0),  // other direction -> kept
            row(2, "Y", "2024-01-02", "09:00:00", "buy", 6.0),   // other symbol -> kept
            row(2, "X", "2024-01-02", "15:30:00", "buy", 7.0),   // other entry_time -> kept
            row(3, "X", "2024-01-02", "09:00:00", "buy", 8.0),   // copy of window 0's -> dropped
            row(3, "X", "2024-01-03", "09:00:00", "buy", 9.0),   // copy of window 1's -> dropped
        };
        const size_t dropped = core::rolling::drop_cross_window_duplicates(table);
        t.eq(dropped, size_t{3}, "de-dup drops exactly the 3 later-window copies");
        t.eq(table.rows.size(), size_t{6}, "de-dup leaves 6 rows");
        std::vector<double> pnls;
        for (const auto& r : table.rows) pnls.push_back(std::get<double>(r[5]));
        t.check(pnls == std::vector<double>({1.0, 2.0, 4.0, 5.0, 6.0, 7.0}), "de-dup keeps the earliest window's copy, in original order");
        t.eq(core::rolling::drop_cross_window_duplicates(table), size_t{0}, "de-dup is idempotent");

        core::data::Table no_keys;
        no_keys.columns = {{"window_id", ColumnType::BigInt}, {"pnl", ColumnType::Double}};
        no_keys.rows = {{Cell{int64_t{0}}, Cell{1.0}}, {Cell{int64_t{1}}, Cell{1.0}}};
        t.eq(core::rolling::drop_cross_window_duplicates(no_keys), size_t{0}, "table without key columns is left untouched");
        t.eq(no_keys.rows.size(), size_t{2}, "table without key columns keeps all rows");
        core::data::Table empty;
        t.eq(core::rolling::drop_cross_window_duplicates(empty), size_t{0}, "empty table: nothing to drop");
    }

    return t.finish();
}
