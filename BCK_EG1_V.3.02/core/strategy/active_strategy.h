// Dispatches to whichever strategy config.json's top-level "strategy_name"
// names (core::config::get_strategy_name()), so every consumer -- the
// simulation engine, the sizing/breakeven-trailing sweeps, rolling
// validation, the date-split pipeline -- can call these without knowing
// which concrete strategy is active. Every function here has the exact same
// signature as its counterpart in a strategy's own signal_provider.h, so a
// consumer only has to swap its #include and `using` declarations to switch
// from one concrete strategy to this dispatcher.
//
// Add a new strategy by: creating strategies/<name>/ with its own
// signal_file_io + signal_provider + config.json (a copy of an existing
// strategy's is a fine starting point), then adding one more branch to each
// function in active_strategy.cpp. Nothing else in this file, or in any
// consumer, needs to change.
#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/strategy/strategy.h"
#include "nlohmann/json.hpp"

namespace core::strategy {

const nlohmann::json& symbol_trading_cfg(const std::string& symbol);

int max_trades_per_day(const std::string& symbol);
std::optional<int> max_trades_per_week(const std::string& symbol);
double margin_stop_out_percent(const std::string& symbol);

std::pair<bool, std::optional<int64_t>> random_daily_signal_settings(const std::string& symbol);

std::vector<TradeSignal> load_signals(
    const std::string& symbol, std::optional<int> year = std::nullopt,
    std::optional<std::chrono::year_month_day> start_date = std::nullopt,
    std::optional<std::chrono::year_month_day> end_date = std::nullopt);

std::vector<int> get_signal_years(const std::string& symbol);

}  // namespace core::strategy
