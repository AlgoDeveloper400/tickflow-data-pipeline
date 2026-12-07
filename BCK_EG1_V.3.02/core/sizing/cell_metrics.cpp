#include "core/sizing/cell_metrics.h"

#include <algorithm>

namespace core::sizing {

CellMetrics compute_cell_metrics(const core::simulation::BacktestResult& backtest_result,
                                  double dollar_risk_per_trade, double take_profit_multiplier,
                                  double initial_capital) {
    CellMetrics m;
    m.total_trades = static_cast<int>(backtest_result.trades.size());
    m.final_capital = backtest_result.trades.empty() ? initial_capital : backtest_result.metrics.final_capital;

    double peak = initial_capital;
    double worst_dd = 0.0;
    double commission_sum = 0.0, slippage_sum = 0.0;
    int filled_count = 0;

    for (const auto& t : backtest_result.trades) {
        peak = std::max(peak, t.fill.capital_after);
        if (peak > 0.0) {
            worst_dd = std::max(worst_dd, (peak - t.fill.capital_after) / peak);
        }

        if (t.fill.reason == "Margin call") {
            ++m.margin_call_count;
            if (!m.first_margin_call_date.has_value()) m.first_margin_call_date = t.date;
        } else if (t.fill.reason == "Insufficient margin") {
            ++m.insufficient_margin_count;
        }
        if (t.fill.lot_size > 0.0) {
            commission_sum += t.fill.commission_usd;
            slippage_sum += t.fill.slippage_usd;
            ++filled_count;
            if (t.fill.reason == "Take profit") ++m.take_profit_hit_count;
        }
    }
    m.max_drawdown_pct = worst_dd;
    m.safe = m.margin_call_count == 0 && m.insufficient_margin_count == 0;

    if (filled_count > 0) {
        m.avg_commission_usd = commission_sum / filled_count;
        m.avg_slippage_usd = slippage_sum / filled_count;
        m.take_profit_hit_rate = static_cast<double>(m.take_profit_hit_count) / filled_count;
    }
    if (dollar_risk_per_trade > 0.0) {
        m.cost_pct_of_risk = (m.avg_commission_usd + m.avg_slippage_usd) / dollar_risk_per_trade;
    }
    m.dollar_reward_per_trade = dollar_risk_per_trade * take_profit_multiplier;

    return m;
}

}  // namespace core::sizing
