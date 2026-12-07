#include "core/execution/commission.h"

#include <algorithm>
#include <cmath>

namespace core::execution {

double commission_usd(double lot_size, double commission_per_lot_usd) {
    return std::max(0.0, commission_per_lot_usd) * std::max(0.0, lot_size);
}

double bid_ask_spread(double bid, double ask) { return std::max(0.0, ask - bid); }

double spread_leg_cost_usd(double spread_price, double lot_size, double point_value) {
    return std::max(0.0, spread_price) * 0.5 * std::max(0.0, lot_size) * point_value;
}

double spread_cost_usd(double entry_spread, double exit_spread, double lot_size, double point_value) {
    return spread_leg_cost_usd(entry_spread, lot_size, point_value) +
           spread_leg_cost_usd(exit_spread, lot_size, point_value);
}

double slippage_cost_usd(double entry_price,
                          double exit_price,
                          double raw_entry,
                          double raw_exit,
                          double lot_size,
                          double point_value) {
    const double lots = std::max(0.0, lot_size);
    const double entry_slip = std::abs(entry_price - raw_entry) * lots * point_value;
    const double exit_slip = std::abs(exit_price - raw_exit) * lots * point_value;
    return entry_slip + exit_slip;
}

double net_pnl_after_commission(double gross, double lot_size, double commission_per_lot_usd) {
    return gross - commission_usd(lot_size, commission_per_lot_usd);
}

double risk_per_lot_at_stop(double stop_distance, double point_value, double commission_per_lot_usd) {
    return stop_distance * point_value + std::max(0.0, commission_per_lot_usd);
}

}  // namespace core::execution
