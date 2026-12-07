// C++ port of core/metrics/metrics.py (Python engine).
//
// The pure array-based functions (sharpe_ratio, profit_factor, total_return,
// win_rate) plus compute_all_metrics(), now that core::simulation::engine has
// a real Trade list to compute them over. get_metric() and everything in
// rolling_metrics.py are still deferred — not used by run_backtest/
// run_portfolio_backtest, so not guessed at here.
//
// sortino_ratio/calmar_ratio/max_drawdown_pct/max_drawdown_duration_days/
// ulcer_index/skewness/excess_kurtosis/value_at_risk_95/
// conditional_value_at_risk_95 are NOT in the original Python engine — added
// 2026-09-11 by design for deeper performance analysis
// (regime/crash-period comparisons need more than Sharpe alone). Mirrored
// exactly in core/metrics/metrics.py (used by the rolling-validation
// reporting path) so every summary.csv, standard or rolling, carries the
// same fields with the same formulas.
#pragma once

#include <chrono>
#include <cstddef>
#include <vector>

namespace core::metrics {

// Matches numpy semantics exactly: np.std() is POPULATION std (ddof=0,
// divides by N, not N-1) — using a sample-std formula here would silently
// diverge from the Python engine.
double sharpe_ratio(const std::vector<double>& returns, double risk_free_rate = 0.0, int periods_per_year = 252);

// Like sharpe_ratio but only penalizes downside volatility (returns below
// the risk-free rate) — a strategy with occasional large wins and steady
// small losses scores better here than on Sharpe, which penalizes upside
// volatility identically to downside. 0.0 if there are no downside periods
// (matches sharpe_ratio's std==0 fallback) or the input is empty.
double sortino_ratio(const std::vector<double>& returns, double risk_free_rate = 0.0, int periods_per_year = 252);

// Returns +infinity if there are profits and zero losses, 0.0 if there are
// neither profits nor losses (matches Python's float("inf") / 0.0 fallback).
double profit_factor(const std::vector<double>& pnl);

double total_return(double final_capital, double initial_capital);

// Fraction of pnl values that are strictly positive. 0.0 for an empty vector.
double win_rate(const std::vector<double>& pnl);

// total_return / max_drawdown_pct -- reward per unit of the worst drawdown
// actually experienced, not a full CAGR/calendar-year annualization (this
// engine's other "annualized" metrics, sharpe/sortino, already stand in for
// periods_per_year with trade count rather than real calendar time — same
// simplification kept here for consistency). 0.0 if max_drawdown_pct is 0.
double calmar_ratio(double total_return_value, double max_drawdown_pct_value);

// Peak-to-trough on the equity curve built by CHAINING each trade's own
// fractional return (pnl[i] / capital_before[i], reconstructed by running
// cumulative sum of pnl from initial_capital) rather than reading a raw
// capital_after column -- exact for this engine's standard (single,
// continuous) backtest path, and the same reconstruction the Python sibling
// of this function uses to stay correct even when its caller's trades span
// multiple independently-reset accounts (stitched rolling-validation
// windows). Fraction (0.15 = 15%). 0.0 if pnl is empty or initial_capital <= 0.
double max_drawdown_pct(const std::vector<double>& pnl, double initial_capital);

// Longest stretch, in calendar days, the equity curve spent below a prior
// peak before climbing back above it -- a still-open drawdown at the last
// trade counts through that trade's date. dates.size() must equal pnl.size().
// 0 if fewer than 2 trades or initial_capital <= 0.
int max_drawdown_duration_days(const std::vector<double>& pnl, double initial_capital,
                                const std::vector<std::chrono::year_month_day>& dates);

// RMS of the percentage drawdown at EVERY point in the equity curve, not
// just the single worst point like max_drawdown_pct -- so it also penalizes
// a drawdown that's shallow but long, which max_drawdown_pct alone can't see.
double ulcer_index(const std::vector<double>& pnl, double initial_capital);

// Population (bias-included) skewness -- negative means a long left tail
// (occasional large losses), positive means a long right tail (occasional
// large wins). 0.0 if fewer than 2 values or the series has zero variance.
double skewness(const std::vector<double>& returns);

// Population EXCESS kurtosis (0.0 for a normal distribution, matching the
// common "excess" convention, not raw kurtosis which would read 3.0 for a
// normal distribution). Positive means fatter tails / more extreme outliers
// than a normal distribution. 0.0 if fewer than 2 values or zero variance.
double excess_kurtosis(const std::vector<double>& returns);

// 95% Value at Risk: the loss magnitude such that 5% of trades were worse,
// reported as a POSITIVE fraction (0.02 = a 2% loss at the 5th percentile).
// Linear-interpolated percentile, matching numpy's default. 0.0 if empty.
double value_at_risk_95(const std::vector<double>& returns);

// 95% Conditional VaR / Expected Shortfall: the average loss GIVEN it's in
// that worst 5% tail (always >= value_at_risk_95), also a positive fraction.
double conditional_value_at_risk_95(const std::vector<double>& returns);

struct AllMetrics {
    double profit_factor = 0.0;
    double total_return = 0.0;
    double sharpe_ratio = 0.0;
    double sortino_ratio = 0.0;
    double calmar_ratio = 0.0;
    double max_drawdown_pct = 0.0;
    int max_drawdown_duration_days = 0;
    double ulcer_index = 0.0;
    double skewness = 0.0;
    double excess_kurtosis = 0.0;
    double value_at_risk_95 = 0.0;
    double conditional_value_at_risk_95 = 0.0;
};

// Matches Python's compute_all_metrics(trades_df, initial_capital): sharpe/
// sortino are computed on pnl/initial_capital with periods_per_year = number
// of trades (matches Python's `n = len(pnl)` passed as periods_per_year — a
// slightly odd reuse of that parameter, but that's what the original does).
// dates must be the same length as pnl, in the same order (one per trade) --
// only used for max_drawdown_duration_days.
// Precondition: pnl is non-empty (Python returns {} for an empty trades_df;
// every call site here only calls this once at least one trade has filled).
AllMetrics compute_all_metrics(const std::vector<double>& pnl, double final_capital, double initial_capital,
                                const std::vector<std::chrono::year_month_day>& dates);

}  // namespace core::metrics
