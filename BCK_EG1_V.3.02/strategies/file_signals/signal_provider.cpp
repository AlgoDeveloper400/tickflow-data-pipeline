#include "strategies/file_signals/signal_provider.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "duckdb.hpp"

#include "core/config/config_loader.h"
#include "core/execution/order_settings.h"
#include "core/strategy/coin_flip.h"
#include "strategies/file_signals/signal_file_io.h"

#ifndef PROJECT_ROOT_DIR
#define PROJECT_ROOT_DIR "."
#endif

namespace strategies::file_signals {

namespace {

std::string to_lower_trim(const std::string& value) {
    size_t start = value.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) return "";
    size_t end = value.find_last_not_of(" \t\n\r");
    std::string trimmed = value.substr(start, end - start + 1);
    std::transform(trimmed.begin(), trimmed.end(), trimmed.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return trimmed;
}

std::optional<double> optional_float(const nlohmann::json& cfg, const std::string& key) {
    if (!cfg.contains(key) || cfg[key].is_null()) {
        return std::nullopt;
    }
    try {
        double out = 0.0;
        if (cfg[key].is_number()) {
            out = cfg[key].get<double>();
        } else if (cfg[key].is_string()) {
            out = std::stod(cfg[key].get<std::string>());
        } else {
            return std::nullopt;
        }
        return std::isfinite(out) ? std::optional<double>(out) : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

// Cache of merged per-symbol configs (the strategy config file never changes
// mid-run, so this is safe).
std::unordered_map<std::string, nlohmann::json>& symbol_cfg_cache() {
    static std::unordered_map<std::string, nlohmann::json> cache;  // key: strategy|symbol
    return cache;
}

duckdb::Connection make_connection() {
    static duckdb::DuckDB db(nullptr);
    return duckdb::Connection(db);
}

// "YYYY-MM-DD" — built manually (not via chrono's std::format specifiers)
// to keep this independent of chrono-formatting library support.
std::string to_date_string(std::chrono::year_month_day date) {
    const int y = static_cast<int>(date.year());
    const unsigned m = static_cast<unsigned>(date.month());
    const unsigned d = static_cast<unsigned>(date.day());
    std::ostringstream out;
    out << std::setfill('0') << std::setw(4) << y << '-' << std::setw(2) << m << '-' << std::setw(2) << d;
    return out.str();
}

// "HH:MM:SS" + a date -> "YYYY-MM-DDTHH:MM:SS".
std::string iso_datetime(std::chrono::year_month_day date, const std::string& time_str) {
    return to_date_string(date) + "T" + time_str;
}

}  // namespace

const nlohmann::json& symbol_trading_cfg(const std::string& symbol) {
    auto& cache = symbol_cfg_cache();
    const std::string cache_key = core::config::get_strategy_name() + "|" + symbol;
    if (auto it = cache.find(cache_key); it != cache.end()) {
        return it->second;
    }

    const auto& cfg = strategy_cfg();
    nlohmann::json merged = cfg.contains("trading") ? cfg["trading"] : nlohmann::json::object();

    if (cfg.contains("symbols") && cfg["symbols"].contains(symbol) && cfg["symbols"][symbol].is_object()) {
        const nlohmann::json overrides = cfg["symbols"][symbol];  // named local, not chained into .items()
        for (const auto& [key, value] : overrides.items()) {
            if (!key.empty() && key[0] == '_') continue;
            merged[key] = value;
        }
    }

    auto [it, _] = cache.emplace(cache_key, std::move(merged));
    return it->second;
}

int max_trades_per_day(const std::string& symbol) {
    const auto& cfg = symbol_trading_cfg(symbol);
    int n = 1;
    try {
        if (cfg.contains("max_signals_per_day") && !cfg["max_signals_per_day"].is_null()) {
            n = cfg["max_signals_per_day"].get<int>();
        } else if (cfg.contains("max_trades_per_day") && !cfg["max_trades_per_day"].is_null()) {
            n = cfg["max_trades_per_day"].get<int>();
        }
    } catch (...) {
        n = 1;
    }
    return std::max(1, n);
}

std::optional<int> max_trades_per_week(const std::string& symbol) {
    const auto& cfg = symbol_trading_cfg(symbol);
    const nlohmann::json* raw = nullptr;
    if (cfg.contains("max_signals_per_week") && !cfg["max_signals_per_week"].is_null()) {
        raw = &cfg["max_signals_per_week"];
    } else if (cfg.contains("max_trades_per_week") && !cfg["max_trades_per_week"].is_null()) {
        raw = &cfg["max_trades_per_week"];
    }
    if (raw == nullptr) {
        return std::nullopt;
    }
    try {
        const int n = raw->is_string() ? std::stoi(raw->get<std::string>()) : raw->get<int>();
        return n > 0 ? std::optional<int>(std::max(1, n)) : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

double margin_stop_out_percent(const std::string& symbol) {
    const auto& cfg = symbol_trading_cfg(symbol);
    try {
        if (cfg.contains("margin_stop_out_percent") && !cfg["margin_stop_out_percent"].is_null()) {
            return cfg["margin_stop_out_percent"].get<double>();
        }
    } catch (...) {
    }
    return 37.0;
}

std::pair<bool, std::optional<int64_t>> random_daily_signal_settings(const std::string& symbol) {
    const auto& cfg = symbol_trading_cfg(symbol);
    const bool randomize = cfg.value("random_daily_signals", false);
    std::optional<int64_t> seed;
    if (cfg.contains("random_seed") && !cfg["random_seed"].is_null()) {
        try {
            seed = cfg["random_seed"].is_string() ? std::stoll(cfg["random_seed"].get<std::string>())
                                                    : cfg["random_seed"].get<int64_t>();
        } catch (...) {
            seed = std::nullopt;
        }
    }
    return {randomize, seed};
}

std::vector<core::strategy::TradeSignal> load_signals(const std::string& symbol, std::optional<int> year,
                                                        std::optional<std::chrono::year_month_day> start_date,
                                                        std::optional<std::chrono::year_month_day> end_date) {
    using namespace std::chrono;
    using core::strategy::TradeSignal;

    std::filesystem::path signal_path;
    try {
        signal_path = find_signal_file(symbol);
    } catch (const std::runtime_error& exc) {
        throw std::runtime_error("No signal file for " + symbol +
                                  ". Place pre-computed signals under " + signal_root().string() + "/" + symbol +
                                  "/. Original error: " + exc.what());
    }

    const auto& cfg = symbol_trading_cfg(symbol);
    if (cfg.value("skip_trade", false)) {
        return {};
    }

    std::ostringstream where;
    where << "date IS NOT NULL AND UPPER(TRIM(CAST(signal AS VARCHAR))) IN ('BUY', 'SELL')";
    if (year.has_value()) {
        where << " AND EXTRACT(year FROM CAST(date AS DATE)) = " << *year;
    }
    if (start_date.has_value()) {
        where << " AND CAST(date AS DATE) >= DATE '" << to_date_string(*start_date) << "'";
    }
    if (end_date.has_value()) {
        where << " AND CAST(date AS DATE) <= DATE '" << to_date_string(*end_date) << "'";
    }

    const auto query = std::format(
        "SELECT (CAST(date AS DATE) - DATE '1970-01-01') AS date_epoch_days, "
        "UPPER(TRIM(CAST(signal AS VARCHAR))) AS signal_u, "
        "TRIM(CAST(entry_time AS VARCHAR)) AS entry_time, "
        "TRIM(CAST(exit_time AS VARCHAR)) AS exit_time, "
        "entry_order_price, stop_loss_price, take_profit_price "
        "FROM '{}' WHERE {} ORDER BY date_epoch_days",
        signal_path.generic_string(), where.str());

    auto con = make_connection();
    auto result = con.Query(query);
    if (result->HasError()) {
        throw std::runtime_error("Failed to read signal file " + signal_path.string() + ": " + result->GetError());
    }

    // stoploss_points and take_profit_multiplier come from each row's own
    // entry_order_price/stop_loss_price/take_profit_price (see below) --
    // config.json's stoploss_points/take_profit_multiplier stay in place
    // only as the sizing/breakeven-trailing sweep tools' grid-search
    // baseline, not for the main backtest path.
    const std::optional<double> lot_size = optional_float(cfg, "lot_size");
    const std::optional<double> breakeven_multiplier =
        cfg.value("enable_breakeven", false) ? optional_float(cfg, "breakeven_multiplier") : std::nullopt;
    const std::optional<double> trailing_stop_multiplier =
        cfg.value("enable_trailing_stop", false) ? optional_float(cfg, "trailing_stop_multiplier") : std::nullopt;
    const bool take_profit_enabled = cfg.value("enable_take_profit", false);

    const auto& root_trading = core::config::get_trading_params();
    const auto order_settings = core::execution::get_order_settings(root_trading, &cfg);
    if (order_settings.normalized_entry_type() != "stop") {
        throw std::runtime_error(
            "file_signals signals carry stop-order price levels "
            "(entry_order_price/stop_loss_price/take_profit_price), not market fills. Set "
            "trading.order_execution.entry_order_type to 'stop' in "
            "strategies/file_signals/config.json (got '" +
            order_settings.normalized_entry_type() + "')");
    }
    const std::string order_execution_summary = order_settings.summary();

    static const std::unordered_map<std::string, std::string> direction_map = {
        {"buy", "buy"}, {"sell", "sell"}, {"long", "buy"}, {"short", "sell"}};

    std::vector<TradeSignal> signals;
    for (auto& row : *result) {
        const int epoch_days = row.GetValue<int>(0);
        const year_month_day trade_date{sys_days{days{epoch_days}}};
        const std::string signal_raw = row.GetValue<std::string>(1);

        const auto dir_it = direction_map.find(to_lower_trim(signal_raw));
        if (dir_it == direction_map.end()) {
            continue;
        }
        const std::string direction = dir_it->second;

        const std::string entry_time_str = row.GetValue<std::string>(2);
        const std::string exit_time_str = row.GetValue<std::string>(3);

        // No usable stop-order price level on this row -- skip it (same as an
        // unrecognized signal value above).
        if (row.IsNull(4) || row.IsNull(5)) {
            continue;
        }
        const double entry_order_price = row.GetValue<double>(4);
        const double stop_loss_price = row.GetValue<double>(5);
        const double stop_distance = std::abs(entry_order_price - stop_loss_price);

        auto entry_rule = core::execution::build_entry_rule(order_settings, entry_order_price, entry_time_str, direction);
        if (!entry_rule.has_value()) {
            continue;
        }

        std::optional<double> row_take_profit_multiplier;
        if (take_profit_enabled && !row.IsNull(6) && stop_distance > 0.0) {
            const double take_profit_price = row.GetValue<double>(6);
            row_take_profit_multiplier = std::abs(take_profit_price - entry_order_price) / stop_distance;
        }

        TradeSignal signal;
        signal.date = trade_date;
        signal.direction = direction;

        signal.entry_rule = std::move(*entry_rule);

        signal.exit_rule.type = "fixed_time";
        signal.exit_rule.start_time = exit_time_str;
        signal.exit_rule.time = exit_time_str;

        signal.stop_rule = std::nullopt;
        signal.risk_per_trade = 0.0;
        signal.stoploss_points = stop_distance;
        signal.lot_size = lot_size;
        signal.breakeven_multiplier = breakeven_multiplier;
        signal.trailing_stop_multiplier = trailing_stop_multiplier;
        signal.take_profit_multiplier = row_take_profit_multiplier;

        TradeSignal::Metadata meta;
        meta.symbol = symbol;
        meta.order_execution_summary = order_execution_summary;
        meta.bar_time = iso_datetime(trade_date, entry_time_str);
        meta.entry_datetime = meta.bar_time;
        meta.entry_time = entry_time_str;
        meta.exit_time = exit_time_str;
        meta.signal_direction = signal_raw;
        signal.metadata = std::move(meta);

        signals.push_back(std::move(signal));
    }

    core::strategy::coin_flip::apply(signals);
    return signals;
}

std::vector<int> get_signal_years(const std::string& symbol) { return read_signal_years(symbol); }

}  // namespace strategies::file_signals
