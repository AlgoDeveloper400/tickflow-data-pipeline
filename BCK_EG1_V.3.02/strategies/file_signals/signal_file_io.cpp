#include "strategies/file_signals/signal_file_io.h"

#include <algorithm>
#include <format>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>

#include "duckdb.hpp"

#include "core/config/config_loader.h"
#include "nlohmann/json.hpp"

#ifndef PROJECT_ROOT_DIR
#define PROJECT_ROOT_DIR "."
#endif

namespace strategies::file_signals {

namespace fs = std::filesystem;

namespace {

// This strategy's own config.json (not the shared root config.json), so signal_root is per strategy.
}  // namespace

const nlohmann::json& strategy_cfg() {
    // Keyed by strategy name: the full pipeline can switch strategy_name mid-process (reload_config).
    static std::mutex mutex;
    static std::map<std::string, nlohmann::json> cache;
    const std::string name = core::config::get_strategy_name();
    const std::lock_guard<std::mutex> lock(mutex);
    if (auto it = cache.find(name); it != cache.end()) return it->second;
    std::ifstream f(std::string(PROJECT_ROOT_DIR) + "/strategies/" + name + "/config.json");
    if (!f.is_open()) {
        throw std::runtime_error("Missing strategies/" + name + "/config.json (config.json strategy_name = '" + name + "')");
    }
    nlohmann::json j;
    f >> j;
    return cache.emplace(name, std::move(j)).first->second;
}

namespace {
}  // namespace

// A relative signal_root in config.json is resolved against the project root.
fs::path signal_root() {
    const fs::path p(strategy_cfg().value("signal_root", std::string()));
    return p.is_absolute() || p.empty() ? p : (fs::path(PROJECT_ROOT_DIR) / p).lexically_normal();
}

std::vector<std::string> list_signal_symbols() {
    const auto base = signal_root();
    std::vector<std::string> symbols;
    if (!fs::is_directory(base)) {
        return symbols;
    }

    std::vector<fs::path> folders;
    for (const auto& entry : fs::directory_iterator(base)) {
        if (entry.is_directory()) {
            folders.push_back(entry.path());
        }
    }
    std::sort(folders.begin(), folders.end());

    for (const auto& folder : folders) {
        bool has_signal_file = false;
        for (const auto& f : fs::directory_iterator(folder)) {
            if (!f.is_regular_file()) continue;
            const auto ext = f.path().extension().string();
            if (ext == ".parquet" || ext == ".csv") {
                has_signal_file = true;
                break;
            }
        }
        if (has_signal_file) {
            symbols.push_back(folder.filename().string());
        }
    }
    return symbols;
}

fs::path signal_output_dir(const std::string& symbol) { return signal_root() / symbol; }

namespace {

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// Picks the file whose stem contains the symbol name (case-insensitive), or
// the first match alphabetically if none do.
fs::path pick_preferred(const std::vector<fs::path>& files, const std::string& symbol) {
    std::vector<fs::path> sorted_files = files;
    std::sort(sorted_files.begin(), sorted_files.end());
    const std::string symbol_lower = to_lower(symbol);
    for (const auto& path : sorted_files) {
        if (to_lower(path.stem().string()).find(symbol_lower) != std::string::npos) {
            return path;
        }
    }
    return sorted_files.front();
}

}  // namespace

fs::path find_signal_file(const std::string& symbol) {
    const auto folder = signal_output_dir(symbol);
    if (!fs::is_directory(folder)) {
        throw std::runtime_error("Signal folder missing: " + folder.string());
    }

    std::vector<fs::path> parquet_files, csv_files;
    for (const auto& f : fs::directory_iterator(folder)) {
        if (!f.is_regular_file()) continue;
        const auto ext = f.path().extension().string();
        if (ext == ".parquet") parquet_files.push_back(f.path());
        if (ext == ".csv") csv_files.push_back(f.path());
    }

    if (!parquet_files.empty()) {
        return pick_preferred(parquet_files, symbol);
    }
    if (csv_files.empty()) {
        throw std::runtime_error("No signal file found in " + folder.string());
    }
    return pick_preferred(csv_files, symbol);
}

namespace {

duckdb::Connection make_connection() {
    static duckdb::DuckDB db(nullptr);
    return duckdb::Connection(db);
}

}  // namespace

std::vector<int> read_signal_years(const std::string& symbol) {
    fs::path path;
    try {
        path = find_signal_file(symbol);
    } catch (const std::runtime_error&) {
        return {};
    }

    auto con = make_connection();
    const auto query = std::format("SELECT DISTINCT EXTRACT(year FROM CAST(date AS DATE)) AS yr FROM '{}' "
                                    "WHERE date IS NOT NULL ORDER BY yr",
                                    path.generic_string());
    auto result = con.Query(query);
    if (result->HasError()) {
        return {};
    }

    std::vector<int> years;
    for (auto& row : *result) {
        years.push_back(row.GetValue<int>(0));
    }
    return years;
}

std::vector<std::chrono::year_month_day> read_signal_dates(const std::string& symbol) {
    fs::path path;
    try {
        path = find_signal_file(symbol);
    } catch (const std::runtime_error&) {
        return {};
    }

    auto con = make_connection();
    const auto query =
        std::format("SELECT DISTINCT (CAST(date AS DATE) - DATE '1970-01-01') AS d FROM '{}' "
                     "WHERE date IS NOT NULL ORDER BY d",
                     path.generic_string());
    auto result = con.Query(query);
    if (result->HasError()) {
        return {};
    }

    using namespace std::chrono;
    std::vector<year_month_day> dates;
    for (auto& row : *result) {
        const int epoch_days = row.GetValue<int>(0);
        dates.push_back(year_month_day{sys_days{days{epoch_days}}});
    }
    return dates;
}

}  // namespace strategies::file_signals
