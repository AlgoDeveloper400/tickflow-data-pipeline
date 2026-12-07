// Signal provider for the bundled "file_signals" -- a placeholder that shows how a strategy plugs into
// the engine. It contains NO trading logic: it only reads pre-computed signals from a file and turns each
// row into a core::strategy::TradeSignal. Write your own strategy by copying this folder (see README).
//
// Signal file schema: <signal_root>/<SYMBOL>/<SYMBOL>.csv (or .parquet), one row per signal:
//   date, signal (BUY/SELL/FLAT), entry_time, exit_time,
//   entry_order_price, stop_loss_price, take_profit_price
// Optional extra columns (symbol, window, ...) are ignored. Entries are stop orders armed at entry_time at
// entry_order_price and closed at exit_time if not stopped / take-profited first. stoploss_points and
// take_profit_multiplier are derived per signal from the three price columns; lot_size comes from config.json.
#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/strategy/strategy.h"
#include "nlohmann/json.hpp"

namespace strategies::file_signals {

// Merged "trading" config for one symbol: this strategy's own config.json
// "trading" section, overridden by symbols[symbol]. Also what gets passed as
// the strategy_trading_cfg argument to core::execution::get_order_settings().
const nlohmann::json& symbol_trading_cfg(const std::string& symbol);

int max_trades_per_day(const std::string& symbol);
std::optional<int> max_trades_per_week(const std::string& symbol);
double margin_stop_out_percent(const std::string& symbol);

// {randomize, seed}.
std::pair<bool, std::optional<int64_t>> random_daily_signal_settings(const std::string& symbol);

// Loads all actionable signals for `symbol`, optionally filtered by year
// and/or an inclusive [start_date, end_date] window. Throws
// std::runtime_error if entry_order_type isn't "stop" for this symbol, or if
// no signal file exists for the symbol.
std::vector<core::strategy::TradeSignal> load_signals(
    const std::string& symbol, std::optional<int> year = std::nullopt,
    std::optional<std::chrono::year_month_day> start_date = std::nullopt,
    std::optional<std::chrono::year_month_day> end_date = std::nullopt);

// Distinct years with at least one row in the symbol's signal file (not
// filtered to actionable rows). Empty if no signal file exists.
std::vector<int> get_signal_years(const std::string& symbol);

}  // namespace strategies::file_signals
