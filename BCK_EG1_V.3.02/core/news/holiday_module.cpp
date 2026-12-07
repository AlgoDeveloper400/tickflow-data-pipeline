#include "core/news/holiday_module.h"

#include <algorithm>
#include <format>
#include <stdexcept>

#include "duckdb.hpp"

#include "core/config/config_loader.h"

namespace core::news {

namespace fs = std::filesystem;

namespace {

std::string to_upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return s;
}

std::string to_upper_trim(const std::string& value) {
    size_t start = value.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) return "";
    size_t end = value.find_last_not_of(" \t\n\r");
    return to_upper(value.substr(start, end - start + 1));
}

duckdb::Connection make_connection() {
    static duckdb::DuckDB db(nullptr);
    return duckdb::Connection(db);
}

}  // namespace

HolidayFilter::HolidayFilter(fs::path holiday_root, std::unordered_map<std::string, std::vector<std::string>> map)
    : holiday_root_(std::move(holiday_root)) {
    if (!fs::is_directory(holiday_root_)) {
        throw std::runtime_error("Holiday root not found: " + holiday_root_.string());
    }
    for (auto& [k, v] : map) {
        std::vector<std::string> upper_v;
        for (auto& c : v) upper_v.push_back(to_upper(c));
        symbol_currency_map_.emplace(to_upper(k), std::move(upper_v));
    }

    for (const auto& entry : fs::directory_iterator(holiday_root_)) {
        if (!entry.is_directory()) continue;
        const std::string code = to_upper_trim(entry.path().filename().string());
        if (code == "ALL") continue;
        bool has_parquet = false;
        for (const auto& f : fs::directory_iterator(entry.path())) {
            if (f.is_regular_file() && f.path().extension() == ".parquet") {
                has_parquet = true;
                break;
            }
        }
        if (has_parquet) available_.insert(code);
    }
}

HolidayFilter HolidayFilter::from_config() {
    const auto& holiday_cfg = core::config::get_holiday_params();
    const auto& news_cfg = core::config::get_news_params();

    std::unordered_map<std::string, std::vector<std::string>> map;
    const nlohmann::json* source = nullptr;
    if (holiday_cfg.contains("symbol_currency_map") && holiday_cfg["symbol_currency_map"].is_object() &&
        !holiday_cfg["symbol_currency_map"].empty()) {
        source = &holiday_cfg["symbol_currency_map"];
    } else if (news_cfg.contains("symbol_currency_map") && news_cfg["symbol_currency_map"].is_object()) {
        source = &news_cfg["symbol_currency_map"];
    }
    if (source != nullptr) {
        for (const auto& [key, value] : source->items()) {
            std::vector<std::string> currencies;
            if (value.is_array()) {
                for (const auto& c : value) currencies.push_back(c.get<std::string>());
            }
            map.emplace(key, std::move(currencies));
        }
    }

    if (!holiday_cfg.contains("holiday_root")) {
        throw std::runtime_error("HolidayFilter::from_config: config.json 'holidays' section missing 'holiday_root'");
    }
    return HolidayFilter(fs::path(holiday_cfg["holiday_root"].get<std::string>()), std::move(map));
}

std::vector<std::string> HolidayFilter::available_currencies() const {
    std::vector<std::string> out(available_.begin(), available_.end());
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> HolidayFilter::currencies_for_symbol(const std::string& symbol) const {
    const std::string sym = to_upper_trim(symbol);

    if (auto it = symbol_currency_map_.find(sym); it != symbol_currency_map_.end()) {
        return it->second;
    }

    std::vector<std::string> matched;
    for (const auto& code : available_) {
        if (sym.find(code) != std::string::npos) matched.push_back(code);
    }
    if (matched.empty() && sym.size() >= 3 && sym.substr(sym.size() - 3) == "USD" && available_.contains("USD")) {
        matched = {"USD"};
    }

    std::sort(matched.begin(), matched.end(), [&](const std::string& a, const std::string& b) {
        const auto pa = sym.find(a);
        const auto pb = sym.find(b);
        if (pa != pb) return pa < pb;
        return a < b;
    });
    matched.erase(std::unique(matched.begin(), matched.end()), matched.end());
    return matched;
}

const std::set<std::chrono::year_month_day>& HolidayFilter::dates_for_currency(const std::string& currency) const {
    const std::string cur = to_upper(currency);
    if (auto it = dates_by_currency_.find(cur); it != dates_by_currency_.end()) {
        return it->second;
    }

    std::set<std::chrono::year_month_day> dates;
    fs::path path = holiday_root_ / cur / (cur + ".parquet");
    if (!fs::exists(path)) {
        const fs::path dir = holiday_root_ / cur;
        if (fs::is_directory(dir)) {
            for (const auto& f : fs::directory_iterator(dir)) {
                if (f.is_regular_file() && f.path().extension() == ".parquet") {
                    path = f.path();
                    break;
                }
            }
        }
    }

    if (fs::exists(path)) {
        // Date strings look like "01 January 2017" / "4 July 2017" — day,
        // full month name, year (not zero-padded). DuckDB's strptime %d/%B
        // handle both, matching pandas' flexible parser for this data.
        const auto query = std::format(
            "SELECT DISTINCT (CAST(strptime(TRIM(CAST(Date AS VARCHAR)), '%d %B %Y') AS DATE) - DATE '1970-01-01') "
            "AS d FROM '{}' WHERE Date IS NOT NULL",
            path.generic_string());
        auto con = make_connection();
        auto result = con.Query(query);
        if (!result->HasError()) {
            using namespace std::chrono;
            for (auto& row : *result) {
                if (row.IsNull(0)) continue;
                const int epoch_days = row.GetValue<int>(0);
                dates.insert(year_month_day{sys_days{days{epoch_days}}});
            }
        }
    }

    auto [it, _] = dates_by_currency_.emplace(cur, std::move(dates));
    return it->second;
}

bool HolidayFilter::is_holiday(std::chrono::year_month_day trade_date, const std::string& symbol) const {
    for (const auto& cur : currencies_for_symbol(symbol)) {
        if (dates_for_currency(cur).contains(trade_date)) return true;
    }
    return false;
}

std::set<std::chrono::year_month_day> HolidayFilter::holiday_dates_for_symbol(const std::string& symbol) const {
    std::set<std::chrono::year_month_day> out;
    for (const auto& cur : currencies_for_symbol(symbol)) {
        const auto& d = dates_for_currency(cur);
        out.insert(d.begin(), d.end());
    }
    return out;
}

namespace {
std::optional<HolidayFilter>& shared_filter_storage() {
    static std::optional<HolidayFilter> instance;
    return instance;
}
}  // namespace

HolidayFilter* get_shared_holiday_filter() {
    if (!core::config::get_holiday_params().value("enabled", false)) {
        return nullptr;
    }
    auto& storage = shared_filter_storage();
    if (!storage.has_value()) {
        storage.emplace(HolidayFilter::from_config());
    }
    return &(*storage);
}

void clear_shared_holiday_filter() { shared_filter_storage().reset(); }

}  // namespace core::news
