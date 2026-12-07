#include "core/sizing/sizing_output.h"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "core/config/config_loader.h"
#include "core/config/run_identity.h"
#include "core/data/table_writer.h"

namespace core::sizing {

namespace {

using core::data::Cell;
using core::data::ColumnType;
using core::data::Table;

// "YYYY-MM-DD" — same manual construction (not chrono's formatting
// facilities) used throughout this codebase, e.g. rolling_pipeline.cpp's
// to_iso_date, for the same reason: independent of chrono-formatting
// library support.
std::string to_iso_date(std::chrono::year_month_day date) {
    std::ostringstream out;
    out << std::setfill('0') << std::setw(4) << static_cast<int>(date.year()) << '-' << std::setw(2)
        << static_cast<unsigned>(date.month()) << '-' << std::setw(2) << static_cast<unsigned>(date.day());
    return out.str();
}

std::filesystem::path csv_dir(const std::filesystem::path& base) {
    const auto d = base / "csv";
    std::filesystem::create_directories(d);
    return d;
}

}  // namespace

std::filesystem::path sizing_root(const std::string& symbol) {
    return std::filesystem::path(core::config::get_paths().output_root) / core::config::get_run_folder_name() /
           "sizing_optimization" / symbol;
}

std::filesystem::path stoploss_lot_root(const std::string& symbol) { return sizing_root(symbol) / "stoploss_lot"; }

void write_sweep_config(const std::filesystem::path& root, const SizingSweepResult& result,
                         const SizingSweepConfig& sweep_config) {
    std::filesystem::create_directories(root);
    std::ofstream out(root / "sweep_config.json");
    if (!out) {
        throw std::runtime_error("Failed to write sweep_config.json in " + root.string());
    }
    out << "{\n"
        << "  \"symbol\": \"" << result.symbol << "\",\n"
        << "  \"base_stoploss_points\": " << result.base_stoploss_points << ",\n"
        << "  \"base_lot_size\": " << result.base_lot_size << ",\n"
        << "  \"take_profit_multiplier\": " << result.take_profit_multiplier << ",\n"
        << "  \"stoploss_multiplier_min\": " << sweep_config.stoploss_multiplier_min << ",\n"
        << "  \"stoploss_multiplier_max\": " << sweep_config.stoploss_multiplier_max << ",\n"
        << "  \"stoploss_steps\": " << sweep_config.stoploss_steps << ",\n"
        << "  \"lot_multiplier_max\": " << sweep_config.lot_multiplier_max << ",\n"
        << "  \"lot_steps\": " << sweep_config.lot_steps << ",\n"
        << "  \"cores\": " << sweep_config.cores << ",\n"
        << "  \"target_risk_min_usd\": " << sweep_config.target_risk_min_usd << ",\n"
        << "  \"target_risk_max_usd\": " << sweep_config.target_risk_max_usd << ",\n"
        << "  \"cell_count\": " << result.cells.size() << "\n"
        << "}\n";
}

void write_sweep_results_csv(const std::filesystem::path& root, const SizingSweepResult& result) {
    Table table;
    table.columns = {
        {"stoploss_points", ColumnType::Double},           {"lot_size", ColumnType::Double},
        {"total_trades", ColumnType::BigInt},              {"margin_call_count", ColumnType::BigInt},
        {"insufficient_margin_count", ColumnType::BigInt}, {"first_margin_call_date", ColumnType::Varchar},
        {"final_capital", ColumnType::Double},              {"max_drawdown_pct", ColumnType::Double},
        {"dollar_risk_per_trade", ColumnType::Double},      {"avg_commission_usd", ColumnType::Double},
        {"avg_slippage_usd", ColumnType::Double},           {"cost_pct_of_risk", ColumnType::Double},
        {"dollar_reward_per_trade", ColumnType::Double},    {"take_profit_hit_count", ColumnType::BigInt},
        {"take_profit_hit_rate", ColumnType::Double},       {"safe", ColumnType::Varchar},
    };
    for (const auto& c : result.cells) {
        table.add_row({
            Cell{c.stoploss_points},
            Cell{c.lot_size},
            Cell{static_cast<int64_t>(c.total_trades)},
            Cell{static_cast<int64_t>(c.margin_call_count)},
            Cell{static_cast<int64_t>(c.insufficient_margin_count)},
            Cell{c.first_margin_call_date.has_value() ? to_iso_date(*c.first_margin_call_date) : std::string()},
            Cell{c.final_capital},
            Cell{c.max_drawdown_pct},
            Cell{c.dollar_risk_per_trade},
            Cell{c.avg_commission_usd},
            Cell{c.avg_slippage_usd},
            Cell{c.cost_pct_of_risk},
            Cell{c.dollar_reward_per_trade},
            Cell{static_cast<int64_t>(c.take_profit_hit_count)},
            Cell{c.take_profit_hit_rate},
            Cell{std::string(c.safe ? "True" : "False")},
        });
    }
    core::data::write_csv(table, csv_dir(root) / "sweep_results.csv");
}

std::filesystem::path breakeven_trailing_root(const std::string& symbol) {
    return sizing_root(symbol) / "breakeven_trailing";
}

void write_breakeven_trailing_sweep_config(const std::filesystem::path& root,
                                            const BreakevenTrailingSweepResult& result,
                                            const BreakevenTrailingSweepConfig& sweep_config) {
    std::filesystem::create_directories(root);
    std::ofstream out(root / "sweep_config.json");
    if (!out) {
        throw std::runtime_error("Failed to write sweep_config.json in " + root.string());
    }
    out << "{\n"
        << "  \"symbol\": \"" << result.symbol << "\",\n"
        << "  \"stoploss_points\": " << result.stoploss_points << ",\n"
        << "  \"lot_size\": " << result.lot_size << ",\n"
        << "  \"dollar_risk_per_trade\": " << result.dollar_risk_per_trade << ",\n"
        << "  \"base_breakeven_multiplier\": " << result.base_breakeven_multiplier << ",\n"
        << "  \"base_trailing_multiplier\": " << result.base_trailing_multiplier << ",\n"
        << "  \"take_profit_multiplier\": " << result.take_profit_multiplier << ",\n"
        << "  \"breakeven_multiplier_min\": " << sweep_config.breakeven_multiplier_min << ",\n"
        << "  \"breakeven_multiplier_max\": " << sweep_config.breakeven_multiplier_max << ",\n"
        << "  \"breakeven_steps\": " << sweep_config.breakeven_steps << ",\n"
        << "  \"trailing_multiplier_min\": " << sweep_config.trailing_multiplier_min << ",\n"
        << "  \"trailing_multiplier_max\": " << sweep_config.trailing_multiplier_max << ",\n"
        << "  \"trailing_steps\": " << sweep_config.trailing_steps << ",\n"
        << "  \"cores\": " << sweep_config.cores << ",\n"
        << "  \"target_risk_min_usd\": " << sweep_config.target_risk_min_usd << ",\n"
        << "  \"target_risk_max_usd\": " << sweep_config.target_risk_max_usd << ",\n"
        << "  \"cell_count\": " << result.cells.size() << "\n"
        << "}\n";
}

void write_breakeven_trailing_results_csv(const std::filesystem::path& root,
                                           const BreakevenTrailingSweepResult& result) {
    Table table;
    table.columns = {
        {"breakeven_multiplier", ColumnType::Double},       {"trailing_multiplier", ColumnType::Double},
        {"total_trades", ColumnType::BigInt},               {"margin_call_count", ColumnType::BigInt},
        {"insufficient_margin_count", ColumnType::BigInt},  {"first_margin_call_date", ColumnType::Varchar},
        {"final_capital", ColumnType::Double},              {"max_drawdown_pct", ColumnType::Double},
        {"avg_commission_usd", ColumnType::Double},         {"avg_slippage_usd", ColumnType::Double},
        {"cost_pct_of_risk", ColumnType::Double},           {"dollar_reward_per_trade", ColumnType::Double},
        {"take_profit_hit_count", ColumnType::BigInt},      {"take_profit_hit_rate", ColumnType::Double},
        {"safe", ColumnType::Varchar},
    };
    for (const auto& c : result.cells) {
        table.add_row({
            Cell{c.breakeven_multiplier},
            Cell{c.trailing_multiplier},
            Cell{static_cast<int64_t>(c.total_trades)},
            Cell{static_cast<int64_t>(c.margin_call_count)},
            Cell{static_cast<int64_t>(c.insufficient_margin_count)},
            Cell{c.first_margin_call_date.has_value() ? to_iso_date(*c.first_margin_call_date) : std::string()},
            Cell{c.final_capital},
            Cell{c.max_drawdown_pct},
            Cell{c.avg_commission_usd},
            Cell{c.avg_slippage_usd},
            Cell{c.cost_pct_of_risk},
            Cell{c.dollar_reward_per_trade},
            Cell{static_cast<int64_t>(c.take_profit_hit_count)},
            Cell{c.take_profit_hit_rate},
            Cell{std::string(c.safe ? "True" : "False")},
        });
    }
    core::data::write_csv(table, csv_dir(root) / "sweep_results.csv");
}

}  // namespace core::sizing
