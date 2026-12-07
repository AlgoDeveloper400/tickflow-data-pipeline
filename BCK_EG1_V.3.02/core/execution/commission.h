// C++ port of core/execution/commission.py (Python engine).
// Broker cost helpers: commission (USD/lot), spread crossing, slippage.
#pragma once

namespace core::execution {

// Round-trip commission for a filled trade.
double commission_usd(double lot_size, double commission_per_lot_usd);

// Bid-ask spread in price units (what brokers quote as "the spread").
double bid_ask_spread(double bid, double ask);

// USD cost of crossing the book on one fill. spread_price is Ask - Bid at
// that tick. Each leg pays half the quoted width vs mid (buy at Ask, sell at
// Bid).
double spread_leg_cost_usd(double spread_price, double lot_size, double point_value);

// Round-trip spread crossing cost in USD. entry_spread / exit_spread must be
// Ask - Bid at each fill tick. Total = half spread on entry + half spread on
// exit (= one full spread width when entry and exit quotes are the same).
double spread_cost_usd(double entry_spread, double exit_spread, double lot_size, double point_value);

// Adverse slippage vs tick bid/ask at fill (USD, entry + exit).
double slippage_cost_usd(double entry_price,
                          double exit_price,
                          double raw_entry,
                          double raw_exit,
                          double lot_size,
                          double point_value);

double net_pnl_after_commission(double gross, double lot_size, double commission_per_lot_usd);

// Total loss per lot at stop including round-trip commission.
double risk_per_lot_at_stop(double stop_distance, double point_value, double commission_per_lot_usd);

}  // namespace core::execution
