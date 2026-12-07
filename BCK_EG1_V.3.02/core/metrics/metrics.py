import numpy as np
import pandas as pd

def sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    if len(returns) == 0:
        return 0.0
    std = np.std(returns)
    if std == 0:
        return 0.0
    excess = returns - risk_free_rate / periods_per_year
    return float(np.mean(excess) / std * np.sqrt(periods_per_year))

def sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    """Like sharpe_ratio but only penalizes downside volatility (excess
    returns below 0) -- a strategy with occasional large wins and steady
    small losses scores better here than on Sharpe. 0.0 if there are no
    downside periods (matches sharpe_ratio's std==0 fallback) or empty input."""
    if len(returns) == 0:
        return 0.0
    excess = returns - risk_free_rate / periods_per_year
    downside = excess[excess < 0]
    if len(downside) == 0:
        return 0.0
    # Standard (target) downside deviation: squared shortfalls are averaged
    # over ALL periods (non-negative ones contribute 0), not just the losing
    # ones -- otherwise a strategy with few losses gets a bigger penalty per
    # loss than one with many. Fixed 2026-09-21; matches metrics.cpp.
    downside_dev = np.sqrt(np.sum(downside ** 2) / len(excess))
    if downside_dev == 0:
        return 0.0
    return float(np.mean(excess) / downside_dev * np.sqrt(periods_per_year))

def profit_factor(pnl: np.ndarray) -> float:
    gross_profit = pnl[pnl > 0].sum()
    gross_loss = np.abs(pnl[pnl < 0].sum())
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return float(gross_profit / gross_loss)

def total_return(final_capital: float, initial_capital: float) -> float:
    return float((final_capital - initial_capital) / initial_capital)

def win_rate(pnl: np.ndarray) -> float:
    if len(pnl) == 0:
        return 0.0
    return float((pnl > 0).sum() / len(pnl))

def calmar_ratio(total_return_value: float, max_drawdown_pct_value: float) -> float:
    """total_return / max_drawdown_pct -- reward per unit of the worst
    drawdown actually experienced, not a full CAGR/calendar-year
    annualization (this module's other "annualized" metrics, sharpe/sortino,
    already stand in for periods_per_year with trade count rather than real
    calendar time -- same simplification kept here for consistency).
    0.0 if max_drawdown_pct_value is 0."""
    if max_drawdown_pct_value == 0:
        return 0.0
    return float(total_return_value / max_drawdown_pct_value)

def _chained_equity(pnl: np.ndarray, capital_before: np.ndarray, initial_capital: float) -> np.ndarray:
    """The equity value after each trade, built by chaining each trade's own
    fractional return (pnl[i] / capital_before[i]) rather than reading a raw
    capital_after column directly. Needed because this module's caller
    (rolling_metrics.py's metrics_from_trades) can be handed trades stitched
    from multiple independently-reset rolling-validation windows, where
    capital_after resets at every window boundary -- plotting or
    drawdown-computing that raw column directly produces a misleading
    sawtooth (capital appears to crash and instantly "recover" at every
    window edge when nothing actually happened). capital_before is exact per
    row regardless of any reset before it (= capital_after - pnl), so this
    stays correct either way. See also core/comparison/strategy_comparison.py's
    _chained_equity(), which fixed the same class of bug for the cross-strategy
    comparison charts."""
    if len(pnl) == 0:
        return np.array([])
    with np.errstate(divide="ignore", invalid="ignore"):
        trade_return = np.where(capital_before != 0, pnl / capital_before, 0.0)
    return initial_capital * np.cumprod(1.0 + trade_return)

def max_drawdown_pct(pnl: np.ndarray, capital_before: np.ndarray, initial_capital: float) -> float:
    """Peak-to-trough on the chained-return equity curve (see _chained_equity).
    Fraction (0.15 = 15%). 0.0 if pnl is empty or initial_capital <= 0."""
    if len(pnl) == 0 or initial_capital <= 0:
        return 0.0
    equity = _chained_equity(pnl, capital_before, initial_capital)
    peak = np.maximum.accumulate(np.concatenate(([initial_capital], equity)))[1:]
    dd = (peak - equity) / peak
    return float(np.max(dd))

def max_drawdown_duration_days(pnl: np.ndarray, capital_before: np.ndarray, initial_capital: float,
                                 dates: pd.Series) -> int:
    """Longest stretch, in calendar days, the equity curve spent below a
    prior peak before climbing back above it -- a still-open drawdown at the
    last trade counts through that trade's date. dates must be the same
    length as pnl, in the same (chronological) order. 0 if fewer than 2
    trades or initial_capital <= 0."""
    if len(pnl) < 2 or len(pnl) != len(dates) or initial_capital <= 0:
        return 0
    equity = _chained_equity(pnl, capital_before, initial_capital)
    dates = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    peak = initial_capital
    peak_date = dates.iloc[0]
    worst_days = 0
    for e, d in zip(equity, dates):
        if e >= peak:
            peak = e
            peak_date = d
        else:
            worst_days = max(worst_days, (d - peak_date).days)
    return int(worst_days)

def ulcer_index(pnl: np.ndarray, capital_before: np.ndarray, initial_capital: float) -> float:
    """RMS of the percentage drawdown at EVERY point in the equity curve, not
    just the single worst point like max_drawdown_pct -- also penalizes a
    drawdown that's shallow but long."""
    if len(pnl) == 0 or initial_capital <= 0:
        return 0.0
    equity = _chained_equity(pnl, capital_before, initial_capital)
    peak = np.maximum.accumulate(np.concatenate(([initial_capital], equity)))[1:]
    dd_pct = (peak - equity) / peak * 100.0
    return float(np.sqrt(np.mean(dd_pct ** 2)))

def skewness(returns: np.ndarray) -> float:
    """Population (bias-included) skewness -- negative means a long left
    tail (occasional large losses), positive a long right tail (occasional
    large wins). 0.0 if fewer than 2 values or zero variance."""
    if len(returns) < 2:
        return 0.0
    std = np.std(returns)
    if std == 0:
        return 0.0
    return float(np.mean(((returns - np.mean(returns)) / std) ** 3))

def excess_kurtosis(returns: np.ndarray) -> float:
    """Population EXCESS kurtosis (0.0 for a normal distribution). Positive
    means fatter tails / more extreme outliers than normal. 0.0 if fewer
    than 2 values or zero variance."""
    if len(returns) < 2:
        return 0.0
    std = np.std(returns)
    if std == 0:
        return 0.0
    return float(np.mean(((returns - np.mean(returns)) / std) ** 4) - 3.0)

def value_at_risk_95(returns: np.ndarray) -> float:
    """95% Value at Risk: the loss magnitude such that 5% of trades were
    worse, reported as a POSITIVE fraction (0.02 = a 2% loss at the 5th
    percentile). Linear-interpolated percentile, matching numpy's default."""
    if len(returns) == 0:
        return 0.0
    return float(-np.percentile(returns, 5))

def conditional_value_at_risk_95(returns: np.ndarray) -> float:
    """95% Conditional VaR / Expected Shortfall: the average loss GIVEN it's
    in that worst 5% tail (always >= value_at_risk_95), also a positive
    fraction."""
    if len(returns) == 0:
        return 0.0
    threshold = np.percentile(returns, 5)
    tail = returns[returns <= threshold]
    if len(tail) == 0:
        return 0.0
    return float(-np.mean(tail))

def compute_all_metrics(trades_df: pd.DataFrame, initial_capital: float) -> dict:
    """Compute standard metrics in one vectorized pass.

    sortino_ratio/calmar_ratio/max_drawdown_pct/max_drawdown_duration_days/
    ulcer_index/skewness/excess_kurtosis/value_at_risk_95/
    conditional_value_at_risk_95 are NOT in the original Python engine --
    added 2026-09-11 by design for deeper performance
    analysis (regime/crash-period comparisons need more than Sharpe alone).
    Mirrored exactly in core/metrics/metrics.h/.cpp (used by the standard,
    non-rolling backtest path) so every summary.csv, standard or rolling,
    carries the same fields with the same formulas."""
    if trades_df.empty:
        return {}
    pnl = trades_df["pnl"].to_numpy(dtype=np.float64)
    capital_after = trades_df["capital_after"].to_numpy(dtype=np.float64)
    capital_before = capital_after - pnl
    final_capital = float(capital_after[-1])
    n = len(pnl)
    normalized_pnl = pnl / float(initial_capital)

    dd_pct = max_drawdown_pct(pnl, capital_before, initial_capital)
    return {
        "profit_factor": profit_factor(pnl),
        "total_return": total_return(final_capital, float(initial_capital)),
        "sharpe_ratio": sharpe_ratio(normalized_pnl, periods_per_year=n),
        "sortino_ratio": sortino_ratio(normalized_pnl, periods_per_year=n),
        "max_drawdown_pct": dd_pct,
        "calmar_ratio": calmar_ratio(total_return(final_capital, float(initial_capital)), dd_pct),
        "max_drawdown_duration_days": max_drawdown_duration_days(
            pnl, capital_before, initial_capital, trades_df["date"]
        ),
        "ulcer_index": ulcer_index(pnl, capital_before, initial_capital),
        "skewness": skewness(normalized_pnl),
        "excess_kurtosis": excess_kurtosis(normalized_pnl),
        "value_at_risk_95": value_at_risk_95(normalized_pnl),
        "conditional_value_at_risk_95": conditional_value_at_risk_95(normalized_pnl),
    }

def get_metric(metric_name: str, trades_df: pd.DataFrame, initial_capital: float):
    if metric_name == "sharpe_ratio":
        pnl = trades_df["pnl"].to_numpy(dtype=np.float64)
        return sharpe_ratio(pnl / initial_capital, periods_per_year=len(pnl))
    elif metric_name == "profit_factor":
        return profit_factor(trades_df["pnl"].to_numpy(dtype=np.float64))
    elif metric_name == "total_return":
        final = trades_df["capital_after"].iloc[-1] if not trades_df.empty else initial_capital
        return total_return(float(final), initial_capital)
    elif metric_name == "win_rate":
        return win_rate(trades_df["pnl"].to_numpy(dtype=np.float64))
    raise ValueError(f"Unknown metric: {metric_name}")
