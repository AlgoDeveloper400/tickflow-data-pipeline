// C++ port of core/news/holiday_module.py (Python engine).
// Market-holiday filter — skip entire trading days.
//
// Data layout (same as economic news): <holiday_root>/<CURRENCY>/<CURRENCY>.parquet
// Columns used: Date (every row in this dataset is a holiday date — no
// impact/IsHoliday filtering, matching the Python source exactly).
#pragma once

#include <chrono>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace core::news {

class HolidayFilter {
public:
    explicit HolidayFilter(std::filesystem::path holiday_root,
                            std::unordered_map<std::string, std::vector<std::string>> symbol_currency_map = {});

    // Reads holiday_root from config's "holidays" section; symbol_currency_map
    // from "holidays" if present, else falls back to the "news" section's map.
    static HolidayFilter from_config();

    std::vector<std::string> available_currencies() const;
    std::vector<std::string> currencies_for_symbol(const std::string& symbol) const;
    bool is_holiday(std::chrono::year_month_day trade_date, const std::string& symbol) const;
    std::set<std::chrono::year_month_day> holiday_dates_for_symbol(const std::string& symbol) const;

private:
    std::filesystem::path holiday_root_;
    std::unordered_map<std::string, std::vector<std::string>> symbol_currency_map_;
    std::unordered_set<std::string> available_;
    mutable std::unordered_map<std::string, std::set<std::chrono::year_month_day>> dates_by_currency_;

    const std::set<std::chrono::year_month_day>& dates_for_currency(const std::string& currency) const;
};

// Process-wide shared filter (loads each currency's parquet once). Returns
// nullptr if holidays.enabled is false in config.json.
HolidayFilter* get_shared_holiday_filter();
void clear_shared_holiday_filter();

}  // namespace core::news
