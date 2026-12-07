// Signal-file I/O for file_signals: locates and inspects the per-symbol signal files.
#pragma once

#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace strategies::file_signals {

// The active strategy's own strategies/<strategy_name>/config.json.
const nlohmann::json& strategy_cfg();

std::filesystem::path signal_root();

// Symbols with at least one .parquet/.csv signal file under signal_root.
std::vector<std::string> list_signal_symbols();

std::filesystem::path signal_output_dir(const std::string& symbol);

// Throws std::runtime_error if no signal folder/file exists for the symbol.
std::filesystem::path find_signal_file(const std::string& symbol);

std::vector<int> read_signal_years(const std::string& symbol);
std::vector<std::chrono::year_month_day> read_signal_dates(const std::string& symbol);

}  // namespace strategies::file_signals
