// run_backtest() check on real tick + signal data, written as PROPERTIES and an
// independent ORACLE rather than pinned numbers (see tests/backtest_props.h for
// why: signal files, lot sizes and execution settings change, and a snapshot of
// the engine's own output would pass by construction).
//
// The fixture window is derived from whatever the active strategy's signals are:
// the first ~40 signal dates of US30. Checked on that window:
//   - the run is deterministic (two runs, identical trades)
//   - capital chain, net = gross - commission, TP/SL exits, metrics wiring (see props)
//   - at most max_trades_per_day trades per calendar day
//   - the initial capital passed in is the one the chain starts from
//   - the max-drawdown stop halts at exactly the trade an independent
//     peak-to-trough scan of the un-stopped run predicts, with the right reason text
#include <algorithm>
#include <chrono>
#include <map>
#include <set>
#include <vector>

#include "core/execution/execution_quality.h"
#include "core/simulation/engine.h"
#include "core/strategy/active_strategy.h"
#include "tests/backtest_props.h"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

namespace {

// First `count` distinct signal dates for a symbol under the active strategy.
std::vector<std::chrono::year_month_day> signal_dates(const std::string& symbol, size_t count) {
    std::set<std::chrono::year_month_day> unique;
    for (const auto& s : core::strategy::load_signals(symbol)) unique.insert(s.date);
    std::vector<std::chrono::year_month_day> out(unique.begin(), unique.end());
    if (out.size() > count) out.resize(count);
    return out;
}

}  // namespace

int run_backtest_regression_check() {
    testutil::Suite t("backtest", "run_backtest on real data: properties + independent oracles (US30)");
    const std::string symbol = "US30";
    const auto dates = signal_dates(symbol, 40);
    t.check(!dates.empty(), "US30 has signals under the active strategy (fixture)");
    if (dates.empty()) return t.finish();

    constexpr double kInitial = 10000.0;
    auto options = [&](double initial) {
        core::simulation::BacktestOptions o;
        o.verbose = false;
        o.initial_capital = initial;
        o.tick_start_date = dates.front();
        o.tick_end_date = dates.back();
        return o;
    };

    const auto a = core::simulation::run_backtest(symbol, options(kInitial));
    const auto rows_a = backtest_props::rows_of(a);
    backtest_props::check_run(t, "US30", rows_a, a.metrics, kInitial);

    // determinism
    const auto b = core::simulation::run_backtest(symbol, options(kInitial));
    const auto rows_b = backtest_props::rows_of(b);
    t.eq(rows_b.size(), rows_a.size(), "second identical run: same trade count");
    t.check(backtest_props::same_trades(rows_a, rows_b, std::min(rows_a.size(), rows_b.size())) && rows_a.size() == rows_b.size(),
            "second identical run: identical trades (deterministic)");
    t.near(b.metrics.final_capital, a.metrics.final_capital, 0, "second identical run: identical final capital");

    // every trade lies inside the requested window, for this symbol, within the per-day cap
    {
        std::map<std::chrono::year_month_day, int> per_day;
        bool in_window = true, right_symbol = true;
        for (const auto& r : rows_a) {
            in_window = in_window && !(r.date < dates.front()) && !(dates.back() < r.date);
            right_symbol = right_symbol && r.symbol == symbol;
            ++per_day[r.date];
        }
        t.check(in_window, "all trades fall inside the requested tick window");
        t.check(right_symbol, "all trades belong to the requested symbol");
        const int cap = core::strategy::max_trades_per_day(symbol);
        bool within_cap = true;
        for (const auto& [day, count] : per_day) within_cap = within_cap && count <= cap;
        t.check(within_cap, "no day has more than max_trades_per_day (" + std::to_string(cap) + ") trades");
    }

    // a different initial capital moves the whole chain (lot scaling may change trade sizes, so only the start is pinned)
    {
        const auto big = core::simulation::run_backtest(symbol, options(50000.0));
        const auto rows_big = backtest_props::rows_of(big);
        backtest_props::check_run(t, "US30@50k", rows_big, big.metrics, 50000.0);
    }

    // max-drawdown stop vs the independent oracle
    backtest_props::check_drawdown_stop(t, "US30 drawdown stop", rows_a, kInitial, [&](double thr) {
        auto o = options(kInitial);
        o.max_drawdown_stop = thr;
        const auto r = core::simulation::run_backtest(symbol, o);
        return std::make_pair(backtest_props::rows_of(r), r.metrics);
    });

    // A threshold that can never trigger (>= 100% is the documented "disabled") leaves the run untouched.
    {
        auto o = options(kInitial);
        o.max_drawdown_stop = 1.0;
        const auto r = core::simulation::run_backtest(symbol, o);
        t.check(!r.metrics.stopped_early, "max_drawdown_stop = 1.0 means disabled");
        t.eq(r.trades.size(), rows_a.size(), "disabled stop: same trades as the default run");
    }

    return t.finish();
}
