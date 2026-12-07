// Shared checks for the real-data backtest suites (single-symbol and portfolio).
//
// These deliberately do NOT compare against pinned numbers: signal files, lot
// sizes and execution settings change over time, and a snapshot of "whatever
// the engine printed" would pass by construction. Instead they assert
// properties every correct run must satisfy no matter what the data is, and
// recompute the derived quantities independently from the trade list:
//   - capital is a running sum of pnl starting at the initial capital
//   - net pnl = gross pnl - commission on every trade
//   - take-profit exits are gross winners, stop-loss exits are gross losers
//   - reported metrics equal metrics recomputed from the trades
//   - the max-drawdown stop halts at exactly the trade an independent
//     peak-to-trough scan of the un-stopped run says it should
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "core/metrics/metrics.h"
#include "core/simulation/engine.h"
#include "tests/test_util.h"

namespace backtest_props {

struct Row {
    std::chrono::year_month_day date;
    std::string symbol;
    std::string direction;
    std::string reason;
    double pnl = 0.0;
    double gross = 0.0;
    double commission = 0.0;
    double capital_after = 0.0;
    double lots = 0.0;
    std::optional<int64_t> entry_ms;
    std::optional<int64_t> exit_ms;
};

inline std::vector<Row> rows_of(const core::simulation::BacktestResult& r) {
    std::vector<Row> out;
    for (const auto& t : r.trades) {
        out.push_back({t.date, t.fill.signal.metadata ? t.fill.signal.metadata->symbol : std::string(), t.fill.signal.direction,
                       t.fill.reason, t.fill.pnl, t.fill.gross_pnl, t.fill.commission_usd, t.fill.capital_after,
                       t.fill.lot_size, t.fill.entry_dt_ms, t.fill.exit_dt_ms});
    }
    return out;
}

inline std::vector<Row> rows_of(const core::simulation::PortfolioBacktestResult& r) {
    std::vector<Row> out;
    for (const auto& t : r.trades) {
        out.push_back({t.date, t.fill.symbol, t.fill.signal.direction, t.fill.reason, t.fill.pnl, t.fill.gross_pnl,
                       t.fill.commission_usd, t.fill.capital_after, t.fill.lot_size, t.fill.entry_dt_ms, t.fill.exit_dt_ms});
    }
    return out;
}

inline bool blown(const core::simulation::BacktestMetrics& m) {
    return m.stopped_early && m.stop_reason.rfind("Account blown", 0) == 0;
}

// Properties of one finished run. `initial` is what the run was started with.
inline void check_run(testutil::Suite& t, const std::string& tag, const std::vector<Row>& rows,
                       const core::simulation::BacktestMetrics& m, double initial) {
    const size_t n = rows.size();
    t.check(n > 0, tag + ": the fixture window produced trades (otherwise nothing below is being tested)");
    if (n == 0) return;

    // capital chain
    bool chain = true, gross_net = true, exits_ok = true, sane = true, dates_sorted = true;
    double prev = initial;
    for (size_t i = 0; i < n; ++i) {
        const auto& r = rows[i];
        const bool last_blown = (i + 1 == n) && blown(m);
        if (!last_blown) chain = chain && std::abs(r.capital_after - (prev + r.pnl)) <= 1e-6 * std::max(1.0, std::abs(prev));
        prev = r.capital_after;
        gross_net = gross_net && std::abs(r.pnl - (r.gross - r.commission)) <= 1e-6 * std::max(1.0, std::abs(r.pnl));
        if (r.reason == "Take profit") exits_ok = exits_ok && r.gross > 0.0;
        if (r.reason == "Stop loss") exits_ok = exits_ok && r.gross < 0.0;
        sane = sane && (r.direction == "buy" || r.direction == "sell") && r.lots > 0.0 && !r.reason.empty();
        if (r.entry_ms && r.exit_ms) sane = sane && *r.entry_ms < *r.exit_ms;
        if (i > 0) dates_sorted = dates_sorted && !(r.date < rows[i - 1].date);
    }
    t.check(chain, tag + ": capital_after[i] == capital_after[i-1] + pnl[i], starting from initial capital");
    t.check(gross_net, tag + ": pnl == gross_pnl - commission on every trade");
    t.check(exits_ok, tag + ": every Take profit is a gross winner and every Stop loss a gross loser");
    t.check(sane, tag + ": direction buy/sell, lots > 0, reason set, entry before exit");
    t.check(dates_sorted, tag + ": trades are in date order");

    // metrics wiring: recompute from the trade list
    std::vector<double> pnl;
    std::vector<std::chrono::year_month_day> dates;
    for (const auto& r : rows) {
        pnl.push_back(r.pnl);
        dates.push_back(r.date);
    }
    const double final_capital = blown(m) ? 0.0 : rows.back().capital_after;
    t.eq(m.total_trades, static_cast<int>(n), tag + ": metrics.total_trades == number of trades");
    t.near(m.final_capital, final_capital, 1e-9, tag + ": metrics.final_capital == last capital_after");
    t.near(m.win_rate, core::metrics::win_rate(pnl), 1e-12, tag + ": metrics.win_rate recomputed from pnl");
    if (!blown(m)) {
        const auto again = core::metrics::compute_all_metrics(pnl, final_capital, initial, dates);
        constexpr double tol = 1e-9;
        t.near(m.core.profit_factor, again.profit_factor, tol, tag + ": profit_factor");
        t.near(m.core.total_return, again.total_return, tol, tag + ": total_return");
        t.near(m.core.sharpe_ratio, again.sharpe_ratio, tol, tag + ": sharpe_ratio");
        t.near(m.core.sortino_ratio, again.sortino_ratio, tol, tag + ": sortino_ratio");
        t.near(m.core.calmar_ratio, again.calmar_ratio, tol, tag + ": calmar_ratio");
        t.near(m.core.max_drawdown_pct, again.max_drawdown_pct, tol, tag + ": max_drawdown_pct");
        t.eq(m.core.max_drawdown_duration_days, again.max_drawdown_duration_days, tag + ": max_drawdown_duration_days");
        t.near(m.core.ulcer_index, again.ulcer_index, tol, tag + ": ulcer_index");
        t.near(m.core.skewness, again.skewness, tol, tag + ": skewness");
        t.near(m.core.excess_kurtosis, again.excess_kurtosis, tol, tag + ": excess_kurtosis");
        t.near(m.core.value_at_risk_95, again.value_at_risk_95, tol, tag + ": value_at_risk_95");
        t.near(m.core.conditional_value_at_risk_95, again.conditional_value_at_risk_95, tol, tag + ": conditional_value_at_risk_95");
        t.near(m.core.total_return, (final_capital - initial) / initial, 1e-9, tag + ": total_return == (final - initial) / initial");
    }
}

inline bool same_trades(const std::vector<Row>& a, const std::vector<Row>& b, size_t upto) {
    if (a.size() < upto || b.size() < upto) return false;
    for (size_t i = 0; i < upto; ++i) {
        if (a[i].pnl != b[i].pnl || a[i].reason != b[i].reason || a[i].symbol != b[i].symbol || !(a[i].date == b[i].date)) return false;
    }
    return true;
}

// Independent max-drawdown-stop oracle: index (0-based) of the trade after which a
// run with threshold `thr` (a fraction) must halt, scanning the un-stopped run's
// capital chain (peak starts at the initial capital and updates before the check).
inline std::optional<size_t> predicted_stop_index(const std::vector<Row>& rows, double initial, double thr,
                                                   double* dd_at_stop = nullptr) {
    double peak = initial;
    for (size_t i = 0; i < rows.size(); ++i) {
        peak = std::max(peak, rows[i].capital_after);
        const double dd = (peak - rows[i].capital_after) / peak;
        if (dd >= thr) {
            if (dd_at_stop) *dd_at_stop = dd;
            return i;
        }
    }
    return std::nullopt;
}

inline double worst_drawdown(const std::vector<Row>& rows, double initial) {
    double peak = initial, worst = 0.0;
    for (const auto& r : rows) {
        peak = std::max(peak, r.capital_after);
        worst = std::max(worst, (peak - r.capital_after) / peak);
    }
    return worst;
}

inline std::string stop_reason_text(double dd, double thr) {
    std::ostringstream out;
    out << "Max drawdown reached (" << std::fixed << std::setprecision(1) << dd * 100.0 << "% >= " << thr * 100.0 << "%)";
    return out.str();
}

// Runs the drawdown-stop oracle given the un-stopped rows and a callback that
// re-runs the same fixture with a max_drawdown_stop and returns rows + metrics.
template <class RunWithStop>
void check_drawdown_stop(testutil::Suite& t, const std::string& tag, const std::vector<Row>& full, double initial,
                          RunWithStop run_with_stop) {
    if (full.empty()) return;
    const double worst = worst_drawdown(full, initial);
    // Halve the worst drawdown so it is guaranteed to trigger; if the fixture never draws down at all,
    // use a threshold it can never reach and expect NO stop.
    const double thr = worst > 0.0 ? worst * 0.5 : 0.005;
    double dd_at_stop = 0.0;
    const auto k = predicted_stop_index(full, initial, thr, &dd_at_stop);
    const auto [rows, metrics] = run_with_stop(thr);
    if (k.has_value()) {
        t.check(metrics.stopped_early, tag + ": run halts early (threshold " + std::to_string(thr) + " is crossed at trade " + std::to_string(*k + 1) + ")");
        t.eq(rows.size(), *k + 1, tag + ": halts on exactly the trade the independent peak-to-trough scan predicts");
        t.check(same_trades(rows, full, std::min(rows.size(), full.size())), tag + ": trades before the halt are identical to the un-stopped run");
        t.eq(metrics.stop_reason, stop_reason_text(dd_at_stop, thr), tag + ": stop_reason text");
    } else {
        t.check(!metrics.stopped_early, tag + ": drawdown never reaches " + std::to_string(thr) + " -> no early stop");
        t.eq(rows.size(), full.size(), tag + ": all trades kept");
        t.eq(metrics.stop_reason, std::string(), tag + ": empty stop_reason");
    }
}

}  // namespace backtest_props
