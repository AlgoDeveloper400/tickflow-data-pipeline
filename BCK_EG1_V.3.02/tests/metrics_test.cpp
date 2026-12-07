// Performance-metrics check: core/metrics/metrics.cpp against the Python
// reference implementation (core/metrics/metrics.py -- the same formulas, kept
// in exact parity on purpose, used by the rolling-validation reports).
//
// Every expected value below was produced by running that Python code on the
// same pnl/date series (see the case comments), NOT by running this C++ code
// and pasting its output. The cases include the degenerate inputs that broke
// charts earlier (all wins -> profit factor +inf; zero variance; a single
// trade; all losses) so their edge-case conventions (0.0 fallbacks, +inf, the
// negative "VaR" when every return is a gain) stay pinned.
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "core/metrics/metrics.h"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

namespace {

using testutil::ymd;

constexpr double kInf = std::numeric_limits<double>::infinity();

struct Expected {
    double profit_factor, total_return, sharpe, sortino, max_dd, calmar;
    int dd_days;
    double ulcer, skew, kurt, var95, cvar95, win_rate;
};

struct Case {
    const char* name;
    double initial;
    std::vector<double> pnl;
    std::vector<std::chrono::year_month_day> dates;
    Expected want;
};

void run_case(testutil::Suite& t, const Case& c) {
    using namespace core::metrics;
    const std::string tag = std::string("[") + c.name + "] ";
    const double final_capital = c.initial + std::accumulate(c.pnl.begin(), c.pnl.end(), 0.0);
    const auto m = compute_all_metrics(c.pnl, final_capital, c.initial, c.dates);
    constexpr double tol = 1e-9;

    t.near(m.profit_factor, c.want.profit_factor, tol, tag + "profit_factor");
    t.near(m.total_return, c.want.total_return, tol, tag + "total_return");
    t.near(m.sharpe_ratio, c.want.sharpe, tol, tag + "sharpe_ratio");
    t.near(m.sortino_ratio, c.want.sortino, tol, tag + "sortino_ratio");
    t.near(m.max_drawdown_pct, c.want.max_dd, tol, tag + "max_drawdown_pct");
    t.near(m.calmar_ratio, c.want.calmar, tol, tag + "calmar_ratio");
    t.eq(m.max_drawdown_duration_days, c.want.dd_days, tag + "max_drawdown_duration_days");
    t.near(m.ulcer_index, c.want.ulcer, tol, tag + "ulcer_index");
    t.near(m.skewness, c.want.skew, tol, tag + "skewness");
    t.near(m.excess_kurtosis, c.want.kurt, tol, tag + "excess_kurtosis");
    t.near(m.value_at_risk_95, c.want.var95, tol, tag + "value_at_risk_95");
    t.near(m.conditional_value_at_risk_95, c.want.cvar95, tol, tag + "conditional_value_at_risk_95");
    t.near(win_rate(c.pnl), c.want.win_rate, tol, tag + "win_rate");

    // No metric may ever be NaN; only profit_factor is allowed to be infinite.
    const double finite_only[] = {m.total_return, m.sharpe_ratio, m.sortino_ratio, m.calmar_ratio, m.max_drawdown_pct,
                                  m.ulcer_index,  m.skewness,     m.excess_kurtosis, m.value_at_risk_95,
                                  m.conditional_value_at_risk_95};
    bool all_finite = true;
    for (double v : finite_only) all_finite = all_finite && std::isfinite(v);
    t.check(all_finite, tag + "no NaN/inf outside profit_factor");
    t.check(!std::isnan(m.profit_factor), tag + "profit_factor is not NaN");
}

}  // namespace

int run_metrics_regression_check() {
    using namespace core::metrics;
    testutil::Suite t("metrics", "performance metrics vs Python reference (core/metrics)");

    // M1: 10 trades on a 3-day cadence from 2024-01-01, initial 10000.
    std::vector<std::chrono::year_month_day> m1_dates;
    {
        const std::chrono::sys_days start = std::chrono::sys_days{ymd(2024, 1, 1)};
        for (int i = 0; i < 10; ++i) m1_dates.push_back(std::chrono::year_month_day{start + std::chrono::days{3 * i}});
    }

    const std::vector<Case> cases = {
        {"M1 mixed", 10000.0, {100, -50, 80, -30, 120, -60, 90, 40, -20, 70}, m1_dates,
         {3.125, 0.034, 1.6742472286777748, 3.9524197172898554, 0.005870841487279845, 5.791333333333332, 3,
          0.2674366871296995, -0.22637355485077873, -1.5723210917427828, 0.00555, 0.006, 0.6}},
        {"M2 all wins", 10000.0, {10, 20, 15, 30},
         {ymd(2024, 1, 2), ymd(2024, 1, 5), ymd(2024, 1, 9), ymd(2024, 1, 20)},
         {kInf, 0.0075, 5.0709255283711, 0.0, 0.0, 0.0, 0, 0.0, 0.43465075957466515, -1.1542857142857144, -0.001075,
          -0.001, 1.0}},
        {"M3 drawdown+recovery", 5000.0, {200, -300, -250, 100, 150, 400, -100, -50, 300, 50, -500, 120},
         {ymd(2024, 1, 2), ymd(2024, 1, 5), ymd(2024, 1, 9), ymd(2024, 1, 20), ymd(2024, 2, 1), ymd(2024, 2, 3),
          ymd(2024, 2, 15), ymd(2024, 3, 1), ymd(2024, 3, 4), ymd(2024, 3, 30), ymd(2024, 4, 2), ymd(2024, 4, 20)},
         {1.1, 0.024, 0.13826940384756525, 0.18627612616951972, 0.10576923076923077, 0.22690909090909092, 30,
          5.739327206333404, -0.4564356978118782, -0.5944269223837737, 0.078, 0.1, 0.5833333333333334}},
        {"M4 single trade", 10000.0, {50.0}, {ymd(2024, 1, 2)},
         {kInf, 0.005, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, -0.005, -0.005, 1.0}},
        {"M5 zero variance", 10000.0, {10, 10, 10}, {ymd(2024, 1, 2), ymd(2024, 1, 3), ymd(2024, 1, 4)},
         {kInf, 0.003, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, -0.001, -0.001, 1.0}},
        {"M6 all losses", 10000.0, {-10, -20, -5, -40},
         {ymd(2024, 1, 2), ymd(2024, 1, 5), ymd(2024, 1, 9), ymd(2024, 1, 20)},
         {0.0, -0.0075, -2.797514424720941, -1.6269784336399213, 0.0075, -1.0, 18, 0.44300112866673375,
          -0.6568077344996993, -1.0989792060491494, 0.0037, 0.004, 0.0}},
    };
    for (const auto& c : cases) run_case(t, c);

    // Empty / undersized inputs: every helper falls back to 0.0 (never NaN, never a throw).
    const std::vector<double> none;
    t.near(sharpe_ratio(none), 0.0, 0, "sharpe_ratio(empty)");
    t.near(sortino_ratio(none), 0.0, 0, "sortino_ratio(empty)");
    t.near(profit_factor(none), 0.0, 0, "profit_factor(empty) = 0 (no profit, no loss)");
    t.near(win_rate(none), 0.0, 0, "win_rate(empty)");
    t.near(skewness({0.01}), 0.0, 0, "skewness(1 value)");
    t.near(excess_kurtosis({0.01}), 0.0, 0, "excess_kurtosis(1 value)");
    t.near(value_at_risk_95(none), 0.0, 0, "value_at_risk_95(empty)");
    t.near(conditional_value_at_risk_95(none), 0.0, 0, "conditional_value_at_risk_95(empty)");
    t.near(max_drawdown_pct(none, 10000.0), 0.0, 0, "max_drawdown_pct(empty)");
    t.near(max_drawdown_pct({-100.0}, 0.0), 0.0, 0, "max_drawdown_pct(initial capital 0)");
    t.near(ulcer_index(none, 10000.0), 0.0, 0, "ulcer_index(empty)");
    t.eq(max_drawdown_duration_days({-100.0}, 10000.0, {ymd(2024, 1, 2)}), 0, "drawdown duration(1 trade) = 0");
    t.near(calmar_ratio(0.5, 0.0), 0.0, 0, "calmar_ratio with zero drawdown = 0");
    t.near(total_return(11000.0, 10000.0), 0.1, 1e-12, "total_return(11000, 10000)");

    // Sortino only penalizes downside: same wins as Sharpe would, but a series
    // with no losing trade has no downside deviation -> 0.0, never a division by zero.
    t.near(sortino_ratio({0.01, 0.02, 0.03}), 0.0, 0, "sortino_ratio with no negative return = 0");
    t.check(sortino_ratio({0.02, -0.01, 0.03, -0.005}) > 0.0, "sortino_ratio positive for a net-winning mixed series");
    // Hand-computed: returns {0.02,-0.01,0.03,-0.005}, mean 0.00875, downside dev is
    // sqrt((0.01^2+0.005^2)/4) over ALL 4 periods = 0.0055901699..., annualized by sqrt(4)=2
    // -> 0.00875/0.0055901699*2 = 3.13049516849...
    t.near(sortino_ratio({0.02, -0.01, 0.03, -0.005}, 0.0, 4), 3.130495168499706, 1e-9,
           "sortino_ratio hand-computed: downside squares averaged over all periods, not just losers");

    // Percentile convention (numpy linear interpolation): VaR on 20 evenly spaced returns.
    std::vector<double> ramp;
    for (int i = 1; i <= 20; ++i) ramp.push_back(-0.001 * i);  // -0.001 ... -0.020
    // 5th percentile of 20 points: position 0.05*19 = 0.95 between sorted[0]=-0.020 and sorted[1]=-0.019.
    t.near(value_at_risk_95(ramp), 0.020 - 0.95 * 0.001, 1e-12, "VaR uses numpy-style linear interpolation");
    // CVaR = mean of values <= that percentile = only sorted[0] (-0.020) -> 0.020.
    t.near(conditional_value_at_risk_95(ramp), 0.020, 1e-12, "CVaR = mean loss at/below the 5th percentile");
    t.check(conditional_value_at_risk_95(ramp) >= value_at_risk_95(ramp), "CVaR >= VaR");

    return t.finish();
}
