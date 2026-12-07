#include "core/reporting/trade_csv_writer.h"

#include <chrono>
#include <iomanip>
#include <sstream>

#include "core/data/table_writer.h"

namespace core::reporting {

namespace {

using core::data::Cell;
using core::data::ColumnType;
using core::data::Table;

// "YYYY-MM-DD" — matches how pandas.to_csv() renders a python datetime.date
// (str(date)). Built manually rather than via chrono's formatting facilities
// for the same reason the rest of the codebase does (see e.g.
// signal_provider.cpp's to_date_string) — independent of chrono-formatting
// library support.
std::string to_date_string(std::chrono::year_month_day date) {
    std::ostringstream out;
    out << std::setfill('0') << std::setw(4) << static_cast<int>(date.year()) << '-' << std::setw(2)
        << static_cast<unsigned>(date.month()) << '-' << std::setw(2) << static_cast<unsigned>(date.day());
    return out.str();
}

// "YYYY-MM-DD HH:MM:SS[.ffffff]" — matches pandas.Timestamp.isoformat(sep=" "):
// microseconds shown as 6 digits when nonzero, omitted entirely when exactly
// zero. Tick data (and therefore entry_dt_ms/exit_dt_ms) is millisecond-
// precision, so the microsecond value is always ms_remainder * 1000 (a
// trailing "000").
std::string ms_to_iso_string(int64_t ms) {
    using namespace std::chrono;
    const auto tp = sys_time<milliseconds>{milliseconds{ms}};
    const auto day_tp = floor<days>(tp);
    const year_month_day ymd{day_tp};
    const int64_t time_of_day_ms = duration_cast<milliseconds>(tp - day_tp).count();

    const int64_t total_seconds = time_of_day_ms / 1000;
    const int64_t remainder_ms = time_of_day_ms % 1000;
    const int hh = static_cast<int>(total_seconds / 3600);
    const int mm = static_cast<int>((total_seconds / 60) % 60);
    const int ss = static_cast<int>(total_seconds % 60);

    std::ostringstream out;
    out << to_date_string(ymd) << ' ' << std::setfill('0') << std::setw(2) << hh << ':' << std::setw(2) << mm << ':'
        << std::setw(2) << ss;
    if (remainder_ms != 0) {
        out << '.' << std::setfill('0') << std::setw(3) << remainder_ms << "000";
    }
    return out.str();
}

Cell text_or_null(const std::optional<std::string>& v) {
    return v.has_value() ? Cell{*v} : Cell{std::monostate{}};
}

Cell num_or_null(const std::optional<double>& v) {
    return v.has_value() ? Cell{*v} : Cell{std::monostate{}};
}

Cell time_or_null(const std::optional<int64_t>& ms) {
    return ms.has_value() ? Cell{ms_to_iso_string(*ms)} : Cell{std::monostate{}};
}

Table build_trades_table(const std::vector<core::simulation::Trade>& trades) {
    Table table;
    table.columns = {
        {"date", ColumnType::Varchar},
        {"direction", ColumnType::Varchar},
        {"entry_price", ColumnType::Double},
        {"actual_entry_time", ColumnType::Varchar},
        {"actual_exit_time", ColumnType::Varchar},
        {"lot_size", ColumnType::Double},
        {"iceberg_slices", ColumnType::BigInt},
        {"iceberg_chunks", ColumnType::Varchar},
        {"stoploss_points", ColumnType::Double},
        {"max_trades_per_week", ColumnType::BigInt},
        {"pnl", ColumnType::Double},
        {"exit_reason", ColumnType::Varchar},
        {"capital_after", ColumnType::Double},
        {"commission_usd", ColumnType::Double},
        {"slippage_usd", ColumnType::Double},
        {"entry_spread", ColumnType::Double},
        {"exit_spread", ColumnType::Double},
        {"spread_cost_usd", ColumnType::Double},
        {"gross_pnl", ColumnType::Double},
        {"symbol", ColumnType::Varchar},
        {"order_execution_summary", ColumnType::Varchar},
        {"bar_time", ColumnType::Varchar},
        {"entry_datetime", ColumnType::Varchar},
        {"entry_time", ColumnType::Varchar},
        {"exit_time", ColumnType::Varchar},
        {"signal_direction", ColumnType::Varchar},
        {"clean_probability", ColumnType::Double},
        {"direction_prob_up", ColumnType::Double},
        {"actual_pattern", ColumnType::Varchar},
        {"actual_direction", ColumnType::Varchar},
        // Intra-trade swing (appended last so every existing column keeps its position);
        // see core/simulation/simulator.h. Charted by core/reporting/trade_swing.py.
        {"mae_usd", ColumnType::Double},
        {"mfe_usd", ColumnType::Double},
        {"risk_usd", ColumnType::Double},
        {"open_pnl_path", ColumnType::Varchar},
    };

    for (const auto& trade : trades) {
        const auto& fill = trade.fill;
        const auto& meta = fill.signal.metadata;

        table.add_row({
            Cell{to_date_string(trade.date)},
            Cell{fill.signal.direction},
            Cell{fill.entry},
            time_or_null(fill.entry_dt_ms),
            time_or_null(fill.exit_dt_ms),
            Cell{fill.lot_size},
            Cell{static_cast<int64_t>(fill.iceberg_slices)},
            Cell{fill.iceberg_chunks},
            num_or_null(fill.signal.stoploss_points),
            trade.max_trades_per_week.has_value() ? Cell{static_cast<int64_t>(*trade.max_trades_per_week)}
                                                    : Cell{std::monostate{}},
            Cell{fill.pnl},
            Cell{fill.reason},
            Cell{fill.capital_after},
            Cell{fill.commission_usd},
            Cell{fill.slippage_usd},
            Cell{fill.entry_spread},
            Cell{fill.exit_spread},
            Cell{fill.spread_cost_usd},
            Cell{fill.gross_pnl},
            meta.has_value() ? Cell{meta->symbol} : Cell{std::monostate{}},
            meta.has_value() ? Cell{meta->order_execution_summary} : Cell{std::monostate{}},
            meta.has_value() ? Cell{meta->bar_time} : Cell{std::monostate{}},
            meta.has_value() ? Cell{meta->entry_datetime} : Cell{std::monostate{}},
            meta.has_value() ? Cell{meta->entry_time} : Cell{std::monostate{}},
            meta.has_value() ? Cell{meta->exit_time} : Cell{std::monostate{}},
            meta.has_value() ? Cell{meta->signal_direction} : Cell{std::monostate{}},
            meta.has_value() ? num_or_null(meta->clean_probability) : Cell{std::monostate{}},
            meta.has_value() ? num_or_null(meta->direction_prob_up) : Cell{std::monostate{}},
            meta.has_value() ? text_or_null(meta->actual_pattern) : Cell{std::monostate{}},
            meta.has_value() ? text_or_null(meta->actual_direction) : Cell{std::monostate{}},
            Cell{fill.mae_usd},
            Cell{fill.mfe_usd},
            Cell{fill.risk_usd},
            Cell{fill.open_pnl_path},
        });
    }
    return table;
}

Table build_portfolio_trades_table(const std::vector<core::simulation::PortfolioTrade>& trades) {
    Table table;
    table.columns = {
        {"date", ColumnType::Varchar},
        {"symbol", ColumnType::Varchar},
        {"direction", ColumnType::Varchar},
        {"entry_price", ColumnType::Double},
        {"actual_entry_time", ColumnType::Varchar},
        {"actual_exit_time", ColumnType::Varchar},
        {"lot_size", ColumnType::Double},
        {"iceberg_slices", ColumnType::BigInt},
        {"iceberg_chunks", ColumnType::Varchar},
        {"stoploss_points", ColumnType::Double},
        {"max_trades_per_week", ColumnType::BigInt},
        {"pnl", ColumnType::Double},
        {"exit_reason", ColumnType::Varchar},
        {"capital_after", ColumnType::Double},
        {"commission_usd", ColumnType::Double},
        {"slippage_usd", ColumnType::Double},
        {"entry_spread", ColumnType::Double},
        {"exit_spread", ColumnType::Double},
        {"spread_cost_usd", ColumnType::Double},
        {"gross_pnl", ColumnType::Double},
        {"order_execution_summary", ColumnType::Varchar},
        {"bar_time", ColumnType::Varchar},
        {"entry_datetime", ColumnType::Varchar},
        {"entry_time", ColumnType::Varchar},
        {"exit_time", ColumnType::Varchar},
        {"signal_direction", ColumnType::Varchar},
        {"clean_probability", ColumnType::Double},
        {"direction_prob_up", ColumnType::Double},
        {"actual_pattern", ColumnType::Varchar},
        {"actual_direction", ColumnType::Varchar},
        // Intra-trade swing (appended last so every existing column keeps its position);
        // see core/simulation/simulator.h. Charted by core/reporting/trade_swing.py.
        {"mae_usd", ColumnType::Double},
        {"mfe_usd", ColumnType::Double},
        {"risk_usd", ColumnType::Double},
        {"open_pnl_path", ColumnType::Varchar},
    };

    for (const auto& trade : trades) {
        const auto& fill = trade.fill;
        const auto& meta = fill.signal.metadata;

        table.add_row({
            Cell{to_date_string(trade.date)},
            Cell{fill.symbol},
            Cell{fill.signal.direction},
            Cell{fill.entry},
            time_or_null(fill.entry_dt_ms),
            time_or_null(fill.exit_dt_ms),
            Cell{fill.lot_size},
            Cell{static_cast<int64_t>(fill.iceberg_slices)},
            Cell{fill.iceberg_chunks},
            num_or_null(fill.signal.stoploss_points),
            trade.max_trades_per_week.has_value() ? Cell{static_cast<int64_t>(*trade.max_trades_per_week)}
                                                    : Cell{std::monostate{}},
            Cell{fill.pnl},
            Cell{fill.reason},
            Cell{fill.capital_after},
            Cell{fill.commission_usd},
            Cell{fill.slippage_usd},
            Cell{fill.entry_spread},
            Cell{fill.exit_spread},
            Cell{fill.spread_cost_usd},
            Cell{fill.gross_pnl},
            meta.has_value() ? Cell{meta->order_execution_summary} : Cell{std::monostate{}},
            meta.has_value() ? Cell{meta->bar_time} : Cell{std::monostate{}},
            meta.has_value() ? Cell{meta->entry_datetime} : Cell{std::monostate{}},
            meta.has_value() ? Cell{meta->entry_time} : Cell{std::monostate{}},
            meta.has_value() ? Cell{meta->exit_time} : Cell{std::monostate{}},
            meta.has_value() ? Cell{meta->signal_direction} : Cell{std::monostate{}},
            meta.has_value() ? num_or_null(meta->clean_probability) : Cell{std::monostate{}},
            meta.has_value() ? num_or_null(meta->direction_prob_up) : Cell{std::monostate{}},
            meta.has_value() ? text_or_null(meta->actual_pattern) : Cell{std::monostate{}},
            meta.has_value() ? text_or_null(meta->actual_direction) : Cell{std::monostate{}},
            Cell{fill.mae_usd},
            Cell{fill.mfe_usd},
            Cell{fill.risk_usd},
            Cell{fill.open_pnl_path},
        });
    }
    return table;
}

Table build_summary_table(const core::simulation::BacktestMetrics& metrics) {
    Table table;
    table.columns = {
        {"profit_factor", ColumnType::Double},          {"total_return", ColumnType::Double},
        {"sharpe_ratio", ColumnType::Double},            {"sortino_ratio", ColumnType::Double},
        {"calmar_ratio", ColumnType::Double},             {"max_drawdown_pct", ColumnType::Double},
        {"max_drawdown_duration_days", ColumnType::BigInt}, {"ulcer_index", ColumnType::Double},
        {"skewness", ColumnType::Double},                {"excess_kurtosis", ColumnType::Double},
        {"value_at_risk_95", ColumnType::Double},        {"conditional_value_at_risk_95", ColumnType::Double},
        {"total_trades", ColumnType::BigInt},
        {"win_rate", ColumnType::Double},         {"final_capital", ColumnType::Double},
        {"stopped_early", ColumnType::Varchar},   {"stop_reason", ColumnType::Varchar},
    };
    table.add_row({
        Cell{metrics.core.profit_factor},
        Cell{metrics.core.total_return},
        Cell{metrics.core.sharpe_ratio},
        Cell{metrics.core.sortino_ratio},
        Cell{metrics.core.calmar_ratio},
        Cell{metrics.core.max_drawdown_pct},
        Cell{static_cast<int64_t>(metrics.core.max_drawdown_duration_days)},
        Cell{metrics.core.ulcer_index},
        Cell{metrics.core.skewness},
        Cell{metrics.core.excess_kurtosis},
        Cell{metrics.core.value_at_risk_95},
        Cell{metrics.core.conditional_value_at_risk_95},
        Cell{static_cast<int64_t>(metrics.total_trades)},
        Cell{metrics.win_rate},
        Cell{metrics.final_capital},
        Cell{std::string(metrics.stopped_early ? "True" : "False")},
        Cell{metrics.stop_reason},
    });
    return table;
}

// Matches save_standard_flat_outputs(..., walk_forward=True)'s summary row:
// {"symbol": ..., "test_start": ..., "test_end": ..., **metrics}.
Table build_out_of_sample_summary_table(const core::simulation::BacktestMetrics& metrics, const std::string& label,
                                         std::chrono::year_month_day test_start,
                                         std::chrono::year_month_day test_end) {
    Table table = build_summary_table(metrics);
    table.columns.insert(table.columns.begin(), {{"symbol", ColumnType::Varchar},
                                                   {"test_start", ColumnType::Varchar},
                                                   {"test_end", ColumnType::Varchar}});
    table.rows[0].insert(table.rows[0].begin(),
                          {Cell{label}, Cell{to_date_string(test_start)}, Cell{to_date_string(test_end)}});
    return table;
}

// Python's tag_trades(): window_id/window_start/window_end go in front, then
// "symbol" if the frame doesn't already carry one (portfolio trades do), then
// the phase's extra columns appended at the end.
Table prepend_window_columns(Table table, const std::string& symbol, int window_id,
                              std::chrono::year_month_day window_start, std::chrono::year_month_day window_end,
                              const std::vector<std::pair<std::string, std::string>>& extra) {
    bool has_symbol = false;
    for (const auto& c : table.columns) {
        if (c.name == "symbol") has_symbol = true;
    }

    Table out;
    out.columns.push_back({"window_id", ColumnType::BigInt});
    out.columns.push_back({"window_start", ColumnType::Varchar});
    out.columns.push_back({"window_end", ColumnType::Varchar});
    if (!has_symbol) out.columns.push_back({"symbol", ColumnType::Varchar});
    for (const auto& c : table.columns) out.columns.push_back(c);
    for (const auto& [key, _] : extra) out.columns.push_back({key, ColumnType::Varchar});

    const std::string start_str = to_date_string(window_start);
    const std::string end_str = to_date_string(window_end);
    for (auto& row : table.rows) {
        std::vector<Cell> tagged;
        tagged.reserve(out.columns.size());
        tagged.push_back(Cell{static_cast<int64_t>(window_id)});
        tagged.push_back(Cell{start_str});
        tagged.push_back(Cell{end_str});
        if (!has_symbol) tagged.push_back(Cell{symbol});
        for (auto& cell : row) tagged.push_back(std::move(cell));
        for (const auto& [_, value] : extra) tagged.push_back(Cell{value});
        out.add_row(std::move(tagged));
    }
    return out;
}

}  // namespace

core::data::Table build_tagged_trades_table(const core::simulation::BacktestResult& result, const std::string& symbol,
                                             int window_id, std::chrono::year_month_day window_start,
                                             std::chrono::year_month_day window_end,
                                             const std::vector<std::pair<std::string, std::string>>& extra) {
    return prepend_window_columns(build_trades_table(result.trades), symbol, window_id, window_start, window_end,
                                   extra);
}

core::data::Table build_tagged_portfolio_trades_table(const core::simulation::PortfolioBacktestResult& result,
                                                       const std::string& label, int window_id,
                                                       std::chrono::year_month_day window_start,
                                                       std::chrono::year_month_day window_end,
                                                       const std::vector<std::pair<std::string, std::string>>& extra) {
    return prepend_window_columns(build_portfolio_trades_table(result.trades), label, window_id, window_start,
                                   window_end, extra);
}

void write_tagged_trades_csv(const core::simulation::BacktestResult& result, const std::string& symbol, int window_id,
                              std::chrono::year_month_day window_start, std::chrono::year_month_day window_end,
                              const std::vector<std::pair<std::string, std::string>>& extra,
                              const std::filesystem::path& csv_out_dir) {
    if (result.trades.empty()) {
        return;
    }
    core::data::write_csv(
        build_tagged_trades_table(result, symbol, window_id, window_start, window_end, extra),
        csv_out_dir / "tagged_trades.csv");
}

void write_tagged_portfolio_trades_csv(const core::simulation::PortfolioBacktestResult& result,
                                        const std::string& label, int window_id,
                                        std::chrono::year_month_day window_start,
                                        std::chrono::year_month_day window_end,
                                        const std::vector<std::pair<std::string, std::string>>& extra,
                                        const std::filesystem::path& csv_out_dir) {
    if (result.trades.empty()) {
        return;
    }
    core::data::write_csv(
        build_tagged_portfolio_trades_table(result, label, window_id, window_start, window_end, extra),
        csv_out_dir / "tagged_trades.csv");
}

void write_combined_trades_csv(const core::data::Table& all_windows, const std::filesystem::path& csv_out_dir) {
    if (all_windows.rows.empty()) {
        return;
    }
    core::data::write_csv(all_windows, csv_out_dir / "all_windows.csv");
}

void write_backtest_csv(const core::simulation::BacktestResult& result, const std::filesystem::path& out_dir) {
    if (result.trades.empty()) {
        return;
    }

    core::data::write_csv(build_trades_table(result.trades), out_dir / "trades.csv");
    core::data::write_csv(build_summary_table(result.metrics), out_dir / "summary.csv");
}

void write_portfolio_backtest_csv(const core::simulation::PortfolioBacktestResult& result,
                                   const std::filesystem::path& out_dir) {
    if (result.trades.empty()) {
        return;
    }

    core::data::write_csv(build_portfolio_trades_table(result.trades), out_dir / "trades.csv");
    core::data::write_csv(build_summary_table(result.metrics), out_dir / "summary.csv");
}

void write_backtest_csv_out_of_sample(const core::simulation::BacktestResult& result, const std::string& symbol,
                                       std::chrono::year_month_day test_start, std::chrono::year_month_day test_end,
                                       const std::filesystem::path& out_dir) {
    if (result.trades.empty()) {
        return;
    }

    core::data::write_csv(build_trades_table(result.trades), out_dir / "trades_out_of_sample.csv");
    core::data::write_csv(build_out_of_sample_summary_table(result.metrics, symbol, test_start, test_end),
                           out_dir / "summary_out_of_sample.csv");
}

void write_portfolio_backtest_csv_out_of_sample(const core::simulation::PortfolioBacktestResult& result,
                                                 const std::string& label, std::chrono::year_month_day test_start,
                                                 std::chrono::year_month_day test_end,
                                                 const std::filesystem::path& out_dir) {
    if (result.trades.empty()) {
        return;
    }

    core::data::write_csv(build_portfolio_trades_table(result.trades), out_dir / "trades_out_of_sample.csv");
    core::data::write_csv(build_out_of_sample_summary_table(result.metrics, label, test_start, test_end),
                           out_dir / "summary_out_of_sample.csv");
}

}  // namespace core::reporting
