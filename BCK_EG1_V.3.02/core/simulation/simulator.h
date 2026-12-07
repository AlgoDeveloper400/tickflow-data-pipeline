// C++ port of core/simulation/simulator.py (Python engine).
// Universal trade simulator: interprets entry_rule/exit_rule from a
// TradeSignal, resolves stop distance and lot size from either an explicit
// (stoploss_points, lot_size) pair or risk_per_trade + stoploss_size, then
// walks the day's ticks applying breakeven, stepped trailing stop, take
// profit, margin-call monitoring, news blackout exits, signal-file EXIT
// rows, and the daily hard close — in that priority order, matching Python
// exactly.
#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include "core/data/data_loader.h"
#include "core/execution/execution_quality.h"
#include "core/execution/iceberg_orders.h"
#include "core/execution/market_depth.h"
#include "core/execution/order_fills.h"
#include "core/execution/order_settings.h"
#include "core/strategy/strategy.h"

namespace core::simulation {

struct TradeSimulationResult {
    double pnl = 0.0;
    std::string reason;
    std::optional<double> entry_price;
    double lot_size = 0.0;
    std::optional<int64_t> entry_dt_ms;
    std::optional<int64_t> exit_dt_ms;
    double commission_usd = 0.0;
    double slippage_usd = 0.0;
    double entry_spread = 0.0;
    double exit_spread = 0.0;
    double entry_spread_cost_usd = 0.0;
    double exit_spread_cost_usd = 0.0;
    double spread_cost_usd = 0.0;
    double gross_pnl = 0.0;
    int iceberg_slices = 1;
    std::string iceberg_chunks;

    // Intra-trade swing -- how far the OPEN profit moved between entry and exit
    // (read-only bookkeeping, never feeds back into pnl). Marked to the raw
    // bid (long) / ask (short) on every tick the position was open, gross of
    // commission and of the exit fill's delay/slippage, so the endpoint can
    // differ slightly from the realised gross_pnl.
    //   mae_usd       worst open P&L reached (<= 0)  -- "max adverse excursion"
    //   mfe_usd       best  open P&L reached (>= 0)  -- "max favourable excursion"
    //   risk_usd      the stop distance in dollars (stop distance x lots x point value);
    //                 dividing the above by it gives R-multiples (-1R = the stop)
    //   open_pnl_path open P&L in dollars sampled at kOpenPnlPathPoints evenly
    //                 spaced moments from entry (first) to exit (last), '|'-joined
    // For an iceberg/large-lot entry the position is treated as fully open from
    // the first slice (slices after the first are small and arrive within ticks).
    double mae_usd = 0.0;
    double mfe_usd = 0.0;
    double risk_usd = 0.0;
    std::string open_pnl_path;
};

// Number of points in TradeSimulationResult::open_pnl_path (0%,5%,...,100% of the trade's life).
inline constexpr int kOpenPnlPathPoints = 21;

// Everything simulate_trade would otherwise look up itself via the signal's
// symbol (get_order_settings/get_iceberg_settings/get_market_depth_settings/
// get_news_min_hours_held_before_exit in Python) — resolved once by the
// caller and passed in, keeping core::simulation from having to reach into
// a specific strategy module. margin_stop_pct matches Python's per-call
// override (defaults to 37.0 there too).
struct SimulateTradeSettings {
    core::execution::OrderExecutionSettings order_settings;
    core::execution::IcebergSettings iceberg_settings;
    core::execution::LargeLotFillSettings depth_settings;
    double news_min_hours_held_before_exit = 0.0;
    double margin_stop_pct = 37.0;
};

// lot_size_multiplier scales signal.lot_size before sizing (core::execution's
// account-growth lot scaling, core/execution/lot_scaling.h) -- 1.0 (default)
// leaves sizing exactly as if the feature didn't exist. The scaled lots are capped at the symbol's
// volume_max (the broker's limit): growth stops at the cap and the trade is still taken. No effect on the
// risk_per_trade/stoploss_size sizing path, which is already dynamic and
// doesn't read signal.lot_size at all.
TradeSimulationResult simulate_trade(const core::execution::TickArrays& ticks,
                                      const core::strategy::TradeSignal& signal,
                                      const core::data::SymbolSpecs& specs,
                                      double capital,
                                      const core::execution::ExecutionProfile& profile,
                                      double commission_per_lot_usd,
                                      double leverage,
                                      const std::vector<bool>* news_blocked,
                                      const SimulateTradeSettings& settings,
                                      std::optional<double> available_margin = std::nullopt,
                                      bool portfolio_book = false,
                                      double lot_size_multiplier = 1.0);

}  // namespace core::simulation
