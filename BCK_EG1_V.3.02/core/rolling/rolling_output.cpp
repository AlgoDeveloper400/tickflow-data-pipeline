#include "core/rolling/rolling_output.h"

#include <ctime>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <variant>

#include "core/config/config_loader.h"
#include "core/config/run_identity.h"
#include "core/data/table_writer.h"
#include "core/metrics/metrics.h"
#include "core/strategy/coin_flip.h"

namespace core::rolling {

namespace {

using core::data::Cell;
using core::data::ColumnType;
using core::data::Table;

std::string to_date_string(std::chrono::year_month_day date) {
    std::ostringstream out;
    out << std::setfill('0') << std::setw(4) << static_cast<int>(date.year()) << '-' << std::setw(2)
        << static_cast<unsigned>(date.month()) << '-' << std::setw(2) << static_cast<unsigned>(date.day());
    return out.str();
}

std::string window_id_dirname(int window_id) {
    std::ostringstream out;
    out << std::setfill('0') << std::setw(3) << window_id;
    return out.str();
}

// Matches Python's datetime.now().isoformat(timespec="seconds") — local time,
// no timezone suffix.
std::string local_timestamp_seconds() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    localtime_s(&tm, &t);
    std::ostringstream out;
    out << std::put_time(&tm, "%Y-%m-%dT%H:%M:%S");
    return out.str();
}

}  // namespace

std::filesystem::path rolling_root(const std::string& symbol) {
    return std::filesystem::path(core::config::get_paths().output_root) / core::config::get_run_folder_name() /
           ("rolling_validation" + core::strategy::coin_flip::mode_suffix()) / symbol;
}

std::filesystem::path backtest_phase_dir(const std::string& symbol) { return rolling_root(symbol) / "01_backtest"; }

std::filesystem::path backtest_window_dir(const std::string& symbol, int window_id) {
    return backtest_phase_dir(symbol) / "by_window" / window_id_dirname(window_id);
}

std::filesystem::path walk_forward_phase_dir(const std::string& symbol) {
    return rolling_root(symbol) / "02_walk_forward";
}

std::filesystem::path wf_window_dir(const std::string& symbol, int window_id) {
    return walk_forward_phase_dir(symbol) / "by_window" / window_id_dirname(window_id);
}

std::filesystem::path wf_window_is_dir(const std::string& symbol, int window_id) {
    return wf_window_dir(symbol, window_id) / "in_sample";
}

std::filesystem::path wf_window_oos_dir(const std::string& symbol, int window_id) {
    return wf_window_dir(symbol, window_id) / "out_of_sample";
}

std::filesystem::path csv_dir(const std::filesystem::path& base) {
    const auto d = base / "csv";
    std::filesystem::create_directories(d);
    return d;
}

std::filesystem::path charts_dir(const std::filesystem::path& base) {
    const auto d = base / "charts";
    std::filesystem::create_directories(d);
    return d;
}

std::filesystem::path backtest_combined_dir(const std::string& symbol) {
    return backtest_phase_dir(symbol) / "combined";
}

std::filesystem::path wf_combined_dir(const std::string& symbol) {
    return walk_forward_phase_dir(symbol) / "combined";
}

std::filesystem::path wf_combined_is_dir(const std::string& symbol) { return wf_combined_dir(symbol) / "in_sample"; }

std::filesystem::path wf_combined_oos_dir(const std::string& symbol) {
    return wf_combined_dir(symbol) / "out_of_sample";
}

void write_window_meta(const std::filesystem::path& folder,
                        const std::vector<std::pair<std::string, std::string>>& fields) {
    std::filesystem::create_directories(folder);
    std::ofstream out(folder / "window.json");
    if (!out) {
        throw std::runtime_error("Failed to write window.json in " + folder.string());
    }
    // Python writes this with json.dump(..., indent=2); values are emitted as
    // JSON strings unless they are already bare numbers, matching how
    // isoformat()'d dates and int counts come out there.
    out << "{\n";
    for (size_t i = 0; i < fields.size(); ++i) {
        const auto& [key, value] = fields[i];
        const bool numeric = !value.empty() &&
                             value.find_first_not_of("-0123456789") == std::string::npos;
        out << "  \"" << key << "\": " << (numeric ? value : "\"" + value + "\"");
        if (i + 1 < fields.size()) out << ',';
        out << '\n';
    }
    out << "}\n";
}

WindowSummaryRow make_summary_row(const std::string& symbol, int window_id, std::chrono::year_month_day start,
                                   std::chrono::year_month_day end, const std::string& period,
                                   const core::simulation::BacktestResult& result) {
    WindowSummaryRow row;
    row.symbol = symbol;
    row.window_id = window_id;
    row.window_start = start;
    row.window_end = end;
    row.period = period;
    row.metrics = result.metrics;

    if (!result.trades.empty()) {
        double sum = 0.0, win_sum = 0.0, loss_sum = 0.0;
        int win_n = 0, loss_n = 0;
        for (const auto& t : result.trades) {
            sum += t.fill.pnl;
            if (t.fill.pnl > 0.0) {
                win_sum += t.fill.pnl;
                ++win_n;
            } else if (t.fill.pnl < 0.0) {
                loss_sum += t.fill.pnl;
                ++loss_n;
            }
        }
        row.net_pnl = sum;
        row.loss_rate = 1.0 - result.metrics.win_rate;
        row.avg_win_pnl = win_n > 0 ? win_sum / win_n : 0.0;
        row.avg_loss_pnl = loss_n > 0 ? loss_sum / loss_n : 0.0;
    }
    return row;
}

WindowSummaryRow make_portfolio_summary_row(const std::string& label, int window_id,
                                             std::chrono::year_month_day start, std::chrono::year_month_day end,
                                             const std::string& period,
                                             const core::simulation::PortfolioBacktestResult& result) {
    WindowSummaryRow row;
    row.symbol = label;
    row.window_id = window_id;
    row.window_start = start;
    row.window_end = end;
    row.period = period;
    row.metrics = result.metrics;

    if (!result.trades.empty()) {
        double sum = 0.0, win_sum = 0.0, loss_sum = 0.0;
        int win_n = 0, loss_n = 0;
        for (const auto& t : result.trades) {
            sum += t.fill.pnl;
            if (t.fill.pnl > 0.0) {
                win_sum += t.fill.pnl;
                ++win_n;
            } else if (t.fill.pnl < 0.0) {
                loss_sum += t.fill.pnl;
                ++loss_n;
            }
        }
        row.net_pnl = sum;
        row.loss_rate = 1.0 - result.metrics.win_rate;
        row.avg_win_pnl = win_n > 0 ? win_sum / win_n : 0.0;
        row.avg_loss_pnl = loss_n > 0 ? loss_sum / loss_n : 0.0;
    }
    return row;
}

WindowSummaryRow make_symbol_slice_summary_row(const std::string& symbol, int window_id,
                                                std::chrono::year_month_day start, std::chrono::year_month_day end,
                                                const std::string& period,
                                                const std::vector<core::simulation::PortfolioTrade>& all_trades) {
    const double initial_capital = core::config::get_trading_params().value("initial_capital", 10000.0);

    WindowSummaryRow row;
    row.symbol = symbol;
    row.window_id = window_id;
    row.window_start = start;
    row.window_end = end;
    row.period = period;
    row.metrics.final_capital = initial_capital;

    std::vector<double> pnl;
    std::vector<std::chrono::year_month_day> trade_dates;
    double win_sum = 0.0, loss_sum = 0.0;
    int win_n = 0, loss_n = 0;
    double last_capital_after = initial_capital;
    bool have_last = false;
    for (const auto& t : all_trades) {
        if (t.fill.symbol != symbol) continue;
        pnl.push_back(t.fill.pnl);
        trade_dates.push_back(t.date);
        if (t.fill.pnl > 0.0) {
            win_sum += t.fill.pnl;
            ++win_n;
        } else if (t.fill.pnl < 0.0) {
            loss_sum += t.fill.pnl;
            ++loss_n;
        }
        last_capital_after = t.fill.capital_after;  // trades are in chronological append order
        have_last = true;
    }

    row.metrics.total_trades = static_cast<int>(pnl.size());
    if (pnl.empty()) {
        return row;
    }

    const double final_capital = have_last ? last_capital_after : initial_capital;
    row.metrics.core = core::metrics::compute_all_metrics(pnl, final_capital, initial_capital, trade_dates);
    row.metrics.win_rate = core::metrics::win_rate(pnl);
    row.metrics.final_capital = final_capital;
    row.net_pnl = std::accumulate(pnl.begin(), pnl.end(), 0.0);
    row.loss_rate = 1.0 - row.metrics.win_rate;
    row.avg_win_pnl = win_n > 0 ? win_sum / win_n : 0.0;
    row.avg_loss_pnl = loss_n > 0 ? loss_sum / loss_n : 0.0;
    return row;
}

size_t drop_cross_window_duplicates(core::data::Table& table) {
    const auto find_col = [&](const char* name) {
        for (size_t i = 0; i < table.columns.size(); ++i) {
            if (table.columns[i].name == name) return static_cast<int>(i);
        }
        return -1;
    };
    const int c_window = find_col("window_id");
    const int c_symbol = find_col("symbol");
    const int c_date = find_col("date");
    const int c_time = find_col("entry_time");
    const int c_dir = find_col("direction");
    if (c_window < 0 || c_symbol < 0 || c_date < 0 || c_time < 0 || c_dir < 0) return 0;

    const auto text = [](const Cell& c) {
        const auto* s = std::get_if<std::string>(&c);
        return s ? *s : std::string();
    };

    std::unordered_map<std::string, int64_t> first_window;
    std::vector<std::vector<Cell>> kept;
    kept.reserve(table.rows.size());
    size_t dropped = 0;
    for (auto& row : table.rows) {
        const auto* wid = std::get_if<int64_t>(&row[c_window]);
        const int64_t window_id = wid ? *wid : -1;
        const std::string key = text(row[c_symbol]) + "|" + text(row[c_date]) + "|" + text(row[c_time]) + "|" +
                                text(row[c_dir]);
        const auto [it, inserted] = first_window.emplace(key, window_id);
        if (!inserted && it->second != window_id) {
            ++dropped;
            continue;
        }
        kept.push_back(std::move(row));
    }
    table.rows = std::move(kept);
    return dropped;
}

void write_summary_by_window(const std::vector<WindowSummaryRow>& rows, const std::filesystem::path& phase_dir) {
    Table table;
    table.columns = {
        {"symbol", ColumnType::Varchar},      {"window_id", ColumnType::BigInt},
        {"window_start", ColumnType::Varchar}, {"window_end", ColumnType::Varchar},
        {"period", ColumnType::Varchar},       {"total_trades", ColumnType::BigInt},
        {"win_rate", ColumnType::Double},      {"loss_rate", ColumnType::Double},
        {"avg_win_pnl", ColumnType::Double},   {"avg_loss_pnl", ColumnType::Double},
        {"profit_factor", ColumnType::Double}, {"total_return", ColumnType::Double},
        {"sharpe_ratio", ColumnType::Double},  {"final_capital", ColumnType::Double},
        {"net_pnl", ColumnType::Double},       {"stopped_early", ColumnType::Varchar},
        {"stop_reason", ColumnType::Varchar},
    };
    for (const auto& r : rows) {
        table.add_row({
            Cell{r.symbol},
            Cell{static_cast<int64_t>(r.window_id)},
            Cell{to_date_string(r.window_start)},
            Cell{to_date_string(r.window_end)},
            Cell{r.period},
            Cell{static_cast<int64_t>(r.metrics.total_trades)},
            Cell{r.metrics.win_rate},
            Cell{r.loss_rate},
            Cell{r.avg_win_pnl},
            Cell{r.avg_loss_pnl},
            Cell{r.metrics.core.profit_factor},
            Cell{r.metrics.core.total_return},
            Cell{r.metrics.core.sharpe_ratio},
            Cell{r.metrics.final_capital},
            Cell{r.net_pnl},
            Cell{std::string(r.metrics.stopped_early ? "True" : "False")},
            Cell{r.metrics.stop_reason},
        });
    }
    core::data::write_csv(table, phase_dir / "summary_by_window.csv");
}

void write_run_manifest(const std::string& symbol, const std::vector<ManifestRow>& rows) {
    Table table;
    table.columns = {
        {"symbol", ColumnType::Varchar},  {"phase", ColumnType::Varchar},   {"window_id", ColumnType::BigInt},
        {"period", ColumnType::Varchar},  {"start", ColumnType::Varchar},   {"end", ColumnType::Varchar},
        {"status", ColumnType::Varchar},  {"trade_count", ColumnType::BigInt},
        {"completed_at", ColumnType::Varchar},
    };
    const std::string now = local_timestamp_seconds();
    for (const auto& r : rows) {
        table.add_row({
            Cell{r.symbol},
            Cell{r.phase},
            Cell{static_cast<int64_t>(r.window_id)},
            Cell{r.period},
            Cell{to_date_string(r.start)},
            Cell{to_date_string(r.end)},
            Cell{r.status},
            Cell{static_cast<int64_t>(r.trade_count)},
            Cell{r.completed_at.empty() ? now : r.completed_at},
        });
    }
    core::data::write_csv(table, rolling_root(symbol) / "run_manifest.csv");
}

}  // namespace core::rolling
