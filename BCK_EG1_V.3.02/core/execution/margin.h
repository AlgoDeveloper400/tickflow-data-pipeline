// C++ port of core/execution/margin.py (Python engine).
// Shared margin calculations for simulator and portfolio reconciliation.
#pragma once

#include <utility>

#include "core/data/data_loader.h"

namespace core::execution {

// Margin required per 1.0 lot (matches simulate_trade when margin_initial > 0), in USD.
// margin_initial is in units of the base asset (MT5 style: IC Markets gold 100 = 100 oz, forex 100000 units), so
// the dollar margin is margin_initial x entry_price / leverage -- except when the base currency is USD, where the
// units already are dollars. entry_price <= 0 (unknown) falls back to treating margin_initial as dollars.
// 0 when the spec has no margin_initial (the portfolio book then uses notional / leverage instead).
double margin_per_lot(const core::data::SymbolSpecs& specs, double leverage, double entry_price = 0.0);

// Total margin to hold `lot_size` lots.
//
// Single-symbol simulator: uses margin_initial only.
// Shared portfolio book: if margin_initial is 0, uses notional / leverage so
// concurrent symbols compete for collateral realistically.
double margin_for_position(const core::data::SymbolSpecs& specs,
                            double lot_size,
                            double entry_price,
                            double leverage,
                            bool portfolio_book = false);

// Rounds `size` down to the nearest multiple of `step` (step <= 0 = no-op).
// Exposed publicly (not file-private, unlike Python's leading-underscore
// naming) because core::execution::market_depth uses it directly too — same
// as the Python version, where market_depth.py imports the "private"
// _normalize_volume from margin.py across modules.
double round_volume(double size, double step);

// Clamps `size` into [min_volume, max_volume], snapped to volume_step.
// Returns 0 if size <= 0.
double normalize_volume(double size, double min_volume, double max_volume, double volume_step);

// Fits `requested_lots` into `available_margin` using the same rules as
// simulate_trade. Returns {filled_lots, margin_used}; filled_lots is 0 when
// below the symbol's minimum volume.
std::pair<double, double> scale_lots_to_available_margin(const core::data::SymbolSpecs& specs,
                                                           double requested_lots,
                                                           double available_margin,
                                                           double leverage,
                                                           double entry_price = 0.0,
                                                           bool portfolio_book = false);

}  // namespace core::execution
