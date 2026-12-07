// run_portfolio_backtest() check (shared account, XAUUSD + US30) on real data, as
// PROPERTIES and an independent ORACLE -- see tests/backtest_props.h. The old
// version of this check was config-gated (it skipped itself unless config.json
// held execution_quality="good" and use_priority=true); these checks hold under
// any config, so it always runs.
//
// Fixture: the first ~50 signal dates across both symbols under the active
// strategy. Checked: capital chain across BOTH symbols in one shared account,
// net = gross - commission, TP/SL exits, metrics wiring, only requested symbols
// trade, per-symbol and total per-day caps (multi_asset.max_total_signals_per_day),
// determinism (when same-timestamp ties are broken by priority rather than a random
// draw), and the max-drawdown stop against an independent peak-to-trough scan.
#include <algorithm>
#include <chrono>
#include <map>
#include <set>
#include <vector>

#include "core/config/config_loader.h"
#include "core/simulation/engine.h"
#include "core/strategy/active_strategy.h"
#include "tests/backtest_props.h"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

int run_portfolio_backtest_regression_check() {
    testutil::Suite t("portfolio", "run_portfolio_backtest on real data: properties + independent oracles (XAUUSD+US30)");
    const std::vector<std::string> symbols = {"XAUUSD", "US30"};

    std::set<std::chrono::year_month_day> unique;
    for (const auto& sym : symbols) {
        for (const auto& s : core::strategy::load_signals(sym)) unique.insert(s.date);
    }
    std::vector<std::chrono::year_month_day> dates(unique.begin(), unique.end());
    t.check(!dates.empty(), "XAUUSD/US30 have signals under the active strategy (fixture)");
    if (dates.empty()) return t.finish();
    if (dates.size() > 50) dates.resize(50);

    constexpr double kInitial = 10000.0;
    auto jobs = [&]() {
        std::vector<core::simulation::PortfolioSymbolJob> out;
        for (const auto& sym : symbols) {
            core::simulation::PortfolioSymbolJob j;
            j.symbol = sym;
            j.tick_start_date = dates.front();
            j.tick_end_date = dates.back();
            out.push_back(j);
        }
        return out;
    };
    auto options = [&](std::optional<double> stop = std::nullopt) {
        core::simulation::PortfolioBacktestOptions o;
        o.verbose = false;
        o.initial_capital = kInitial;
        o.max_drawdown_stop = stop;
        return o;
    };

    const auto a = core::simulation::run_portfolio_backtest(jobs(), options());
    const auto rows_a = backtest_props::rows_of(a);
    backtest_props::check_run(t, "portfolio", rows_a, a.metrics, kInitial);

    // symbols / per-day caps
    {
        std::map<std::chrono::year_month_day, int> total_per_day;
        std::map<std::pair<std::chrono::year_month_day, std::string>, int> per_symbol_day;
        bool symbols_ok = true, in_window = true;
        for (const auto& r : rows_a) {
            symbols_ok = symbols_ok && std::find(symbols.begin(), symbols.end(), r.symbol) != symbols.end();
            in_window = in_window && !(r.date < dates.front()) && !(dates.back() < r.date);
            ++total_per_day[r.date];
            ++per_symbol_day[{r.date, r.symbol}];
        }
        t.check(symbols_ok, "only the requested symbols trade");
        t.check(in_window, "all trades fall inside the requested window");
        bool sym_cap_ok = true;
        for (const auto& [key, count] : per_symbol_day) sym_cap_ok = sym_cap_ok && count <= core::strategy::max_trades_per_day(key.second);
        t.check(sym_cap_ok, "no symbol exceeds its max_trades_per_day on any day");
        if (const auto cap = core::config::get_max_total_signals_per_day(); cap.has_value()) {
            bool total_ok = true;
            for (const auto& [day, count] : total_per_day) total_ok = total_ok && count <= *cap;
            t.check(total_ok, "no day exceeds multi_asset.max_total_signals_per_day (" + std::to_string(*cap) + ")");
        }
        // Shared account: a portfolio run has one capital chain, so trades from both symbols interleave in it.
        std::set<std::string> seen;
        for (const auto& r : rows_a) seen.insert(r.symbol);
        t.note("symbols that traded in the fixture window: " + std::to_string(seen.size()) + " of " + std::to_string(symbols.size()));
    }

    // determinism (only meaningful when ties aren't broken by an unseeded random draw)
    if (core::config::get_use_priority()) {
        const auto b = core::simulation::run_portfolio_backtest(jobs(), options());
        const auto rows_b = backtest_props::rows_of(b);
        t.check(rows_b.size() == rows_a.size() && backtest_props::same_trades(rows_a, rows_b, rows_a.size()),
                "second identical run: identical trades (deterministic)");
    } else {
        t.note("multi_asset.use_priority=false: same-timestamp ties use a random draw, so the run-twice determinism "
                "check is skipped (everything else above still applies)");
    }

    // max-drawdown stop vs the independent oracle
    backtest_props::check_drawdown_stop(t, "portfolio drawdown stop", rows_a, kInitial, [&](double thr) {
        const auto r = core::simulation::run_portfolio_backtest(jobs(), options(thr));
        return std::make_pair(backtest_props::rows_of(r), r.metrics);
    });

    return t.finish();
}
