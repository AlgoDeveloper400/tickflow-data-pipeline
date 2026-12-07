#include "core/metrics/metrics.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace core::metrics {

namespace {

double mean(const std::vector<double>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
}

// np.std(): population standard deviation (ddof=0) — divides by N, not N-1.
double population_std(const std::vector<double>& values) {
    const double m = mean(values);
    double sum_sq = 0.0;
    for (double v : values) {
        const double d = v - m;
        sum_sq += d * d;
    }
    return std::sqrt(sum_sq / static_cast<double>(values.size()));
}

// The equity value after each trade, built by chaining each trade's own
// fractional return rather than just adding pnl to a running total directly
// -- see max_drawdown_pct's doc comment in metrics.h for why. For this
// engine's standard (continuous, never-reset) backtest path the two are
// numerically identical; written this way to match the Python sibling
// exactly and to stay correct if this function is ever reused somewhere the
// underlying capital isn't one continuous account.
std::vector<double> chained_equity(const std::vector<double>& pnl, double initial_capital) {
    std::vector<double> equity;
    equity.reserve(pnl.size());
    double capital_before = initial_capital;
    double curve = initial_capital;
    for (double p : pnl) {
        const double ret = capital_before != 0.0 ? p / capital_before : 0.0;
        curve *= (1.0 + ret);
        equity.push_back(curve);
        capital_before += p;
    }
    return equity;
}

// Linear-interpolated percentile, matching numpy.percentile's default method.
double percentile(std::vector<double> values, double pct) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double idx = pct / 100.0 * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    if (lo == hi) return values[lo];
    const double frac = idx - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

}  // namespace

double sharpe_ratio(const std::vector<double>& returns, double risk_free_rate, int periods_per_year) {
    if (returns.empty()) {
        return 0.0;
    }
    const double std = population_std(returns);
    if (std == 0.0) {
        return 0.0;
    }

    const double per_period_rf = risk_free_rate / static_cast<double>(periods_per_year);
    std::vector<double> excess(returns.size());
    for (size_t i = 0; i < returns.size(); ++i) {
        excess[i] = returns[i] - per_period_rf;
    }

    return mean(excess) / std * std::sqrt(static_cast<double>(periods_per_year));
}

double sortino_ratio(const std::vector<double>& returns, double risk_free_rate, int periods_per_year) {
    if (returns.empty()) {
        return 0.0;
    }
    const double per_period_rf = risk_free_rate / static_cast<double>(periods_per_year);
    std::vector<double> excess(returns.size());
    for (size_t i = 0; i < returns.size(); ++i) {
        excess[i] = returns[i] - per_period_rf;
    }

    double sum_sq_down = 0.0;
    for (double e : excess) {
        if (e < 0.0) sum_sq_down += e * e;
    }
    const double downside_dev = std::sqrt(sum_sq_down / static_cast<double>(excess.size()));
    if (downside_dev == 0.0) {
        return 0.0;
    }

    return mean(excess) / downside_dev * std::sqrt(static_cast<double>(periods_per_year));
}

double profit_factor(const std::vector<double>& pnl) {
    double gross_profit = 0.0;
    double gross_loss = 0.0;
    for (double v : pnl) {
        if (v > 0.0) gross_profit += v;
        if (v < 0.0) gross_loss += v;
    }
    gross_loss = std::abs(gross_loss);

    if (gross_loss == 0.0) {
        return gross_profit > 0.0 ? std::numeric_limits<double>::infinity() : 0.0;
    }
    return gross_profit / gross_loss;
}

double total_return(double final_capital, double initial_capital) {
    return (final_capital - initial_capital) / initial_capital;
}

double win_rate(const std::vector<double>& pnl) {
    if (pnl.empty()) {
        return 0.0;
    }
    size_t wins = 0;
    for (double v : pnl) {
        if (v > 0.0) ++wins;
    }
    return static_cast<double>(wins) / static_cast<double>(pnl.size());
}

double calmar_ratio(double total_return_value, double max_drawdown_pct_value) {
    if (max_drawdown_pct_value == 0.0) {
        return 0.0;
    }
    return total_return_value / max_drawdown_pct_value;
}

double max_drawdown_pct(const std::vector<double>& pnl, double initial_capital) {
    if (pnl.empty() || initial_capital <= 0.0) {
        return 0.0;
    }
    const auto equity = chained_equity(pnl, initial_capital);
    double peak = initial_capital;
    double worst = 0.0;
    for (double e : equity) {
        peak = std::max(peak, e);
        worst = std::max(worst, (peak - e) / peak);
    }
    return worst;
}

int max_drawdown_duration_days(const std::vector<double>& pnl, double initial_capital,
                                const std::vector<std::chrono::year_month_day>& dates) {
    if (pnl.size() < 2 || pnl.size() != dates.size() || initial_capital <= 0.0) {
        return 0;
    }
    using namespace std::chrono;
    const auto equity = chained_equity(pnl, initial_capital);
    double peak = initial_capital;
    year_month_day peak_date = dates.front();
    int worst_days = 0;
    for (size_t i = 0; i < equity.size(); ++i) {
        if (equity[i] >= peak) {
            peak = equity[i];
            peak_date = dates[i];
        } else {
            const auto days_under = sys_days{dates[i]} - sys_days{peak_date};
            worst_days = std::max(worst_days, static_cast<int>(days_under.count()));
        }
    }
    return worst_days;
}

double ulcer_index(const std::vector<double>& pnl, double initial_capital) {
    if (pnl.empty() || initial_capital <= 0.0) {
        return 0.0;
    }
    const auto equity = chained_equity(pnl, initial_capital);
    double peak = initial_capital;
    double sum_sq = 0.0;
    for (double e : equity) {
        peak = std::max(peak, e);
        const double dd_pct = (peak - e) / peak * 100.0;
        sum_sq += dd_pct * dd_pct;
    }
    return std::sqrt(sum_sq / static_cast<double>(equity.size()));
}

double skewness(const std::vector<double>& returns) {
    if (returns.size() < 2) {
        return 0.0;
    }
    const double sd = population_std(returns);
    if (sd == 0.0) {
        return 0.0;
    }
    const double m = mean(returns);
    double sum_cubed = 0.0;
    for (double v : returns) {
        const double d = (v - m) / sd;
        sum_cubed += d * d * d;
    }
    return sum_cubed / static_cast<double>(returns.size());
}

double excess_kurtosis(const std::vector<double>& returns) {
    if (returns.size() < 2) {
        return 0.0;
    }
    const double sd = population_std(returns);
    if (sd == 0.0) {
        return 0.0;
    }
    const double m = mean(returns);
    double sum_fourth = 0.0;
    for (double v : returns) {
        const double d = (v - m) / sd;
        sum_fourth += d * d * d * d;
    }
    return sum_fourth / static_cast<double>(returns.size()) - 3.0;
}

double value_at_risk_95(const std::vector<double>& returns) {
    if (returns.empty()) {
        return 0.0;
    }
    return -percentile(returns, 5.0);
}

double conditional_value_at_risk_95(const std::vector<double>& returns) {
    if (returns.empty()) {
        return 0.0;
    }
    const double threshold = percentile(returns, 5.0);
    double sum = 0.0;
    int count = 0;
    for (double v : returns) {
        if (v <= threshold) {
            sum += v;
            ++count;
        }
    }
    if (count == 0) {
        return 0.0;
    }
    return -(sum / static_cast<double>(count));
}

AllMetrics compute_all_metrics(const std::vector<double>& pnl, double final_capital, double initial_capital,
                                const std::vector<std::chrono::year_month_day>& dates) {
    std::vector<double> normalized_pnl(pnl.size());
    for (size_t i = 0; i < pnl.size(); ++i) {
        normalized_pnl[i] = pnl[i] / initial_capital;
    }

    AllMetrics out;
    out.profit_factor = profit_factor(pnl);
    out.total_return = total_return(final_capital, initial_capital);
    out.sharpe_ratio = sharpe_ratio(normalized_pnl, 0.0, static_cast<int>(pnl.size()));
    out.sortino_ratio = sortino_ratio(normalized_pnl, 0.0, static_cast<int>(pnl.size()));
    out.max_drawdown_pct = max_drawdown_pct(pnl, initial_capital);
    out.calmar_ratio = calmar_ratio(out.total_return, out.max_drawdown_pct);
    out.max_drawdown_duration_days = max_drawdown_duration_days(pnl, initial_capital, dates);
    out.ulcer_index = ulcer_index(pnl, initial_capital);
    out.skewness = skewness(normalized_pnl);
    out.excess_kurtosis = excess_kurtosis(normalized_pnl);
    out.value_at_risk_95 = value_at_risk_95(normalized_pnl);
    out.conditional_value_at_risk_95 = conditional_value_at_risk_95(normalized_pnl);
    return out;
}

}  // namespace core::metrics
