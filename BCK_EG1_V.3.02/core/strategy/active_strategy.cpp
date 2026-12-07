#include "core/strategy/active_strategy.h"

#include <filesystem>
#include <mutex>
#include <stdexcept>

#include "core/config/config_loader.h"
#include "strategies/file_signals/signal_provider.h"

#ifndef PROJECT_ROOT_DIR
#define PROJECT_ROOT_DIR "."
#endif

namespace core::strategy {

namespace {

namespace provider = strategies::file_signals;

// A strategy is "registered" simply by having strategies/<name>/config.json. All bundled strategies share the
// generic file-signal provider (strategies/file_signals); give a strategy its own provider by adding a branch
// to each function below. An unknown name fails loudly instead of silently running the wrong strategy.
void check_registered() {
    static std::mutex mutex;
    static std::string last_ok;
    const std::string n = core::config::get_strategy_name();
    const std::lock_guard<std::mutex> lock(mutex);
    if (n == last_ok) return;
    if (!std::filesystem::exists(std::filesystem::path(PROJECT_ROOT_DIR) / "strategies" / n / "config.json")) {
        throw std::runtime_error("config.json's strategy_name '" + n + "' has no strategies/" + n +
                                 "/config.json -- see README 'Writing a strategy'.");
    }
    last_ok = n;
}

}  // namespace

const nlohmann::json& symbol_trading_cfg(const std::string& symbol) {
    check_registered();
    return provider::symbol_trading_cfg(symbol);
}

int max_trades_per_day(const std::string& symbol) {
    check_registered();
    return provider::max_trades_per_day(symbol);
}

std::optional<int> max_trades_per_week(const std::string& symbol) {
    check_registered();
    return provider::max_trades_per_week(symbol);
}

double margin_stop_out_percent(const std::string& symbol) {
    check_registered();
    return provider::margin_stop_out_percent(symbol);
}

std::pair<bool, std::optional<int64_t>> random_daily_signal_settings(const std::string& symbol) {
    check_registered();
    return provider::random_daily_signal_settings(symbol);
}

std::vector<TradeSignal> load_signals(const std::string& symbol, std::optional<int> year,
                                       std::optional<std::chrono::year_month_day> start_date,
                                       std::optional<std::chrono::year_month_day> end_date) {
    check_registered();
    return provider::load_signals(symbol, year, start_date, end_date);
}

std::vector<int> get_signal_years(const std::string& symbol) {
    check_registered();
    return provider::get_signal_years(symbol);
}

}  // namespace core::strategy
