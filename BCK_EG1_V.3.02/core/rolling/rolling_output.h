// C++ port of the path/CSV helpers from core/rolling/rolling_output.py and
// core/metrics/rolling_metrics.py (Python engine).
//
// Covers the full Python output layout: per-window csv/ + window.json, the
// per-phase summary_by_window.csv, the stitched combined/ directories, and
// run_manifest.csv. Both the single-symbol and portfolio paths use these.
#pragma once

#include <chrono>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "core/data/table_writer.h"
#include "core/simulation/engine.h"

namespace core::rolling {

std::filesystem::path rolling_root(const std::string& symbol);
std::filesystem::path backtest_phase_dir(const std::string& symbol);
std::filesystem::path backtest_window_dir(const std::string& symbol, int window_id);
std::filesystem::path walk_forward_phase_dir(const std::string& symbol);
std::filesystem::path wf_window_dir(const std::string& symbol, int window_id);
std::filesystem::path wf_window_is_dir(const std::string& symbol, int window_id);
std::filesystem::path wf_window_oos_dir(const std::string& symbol, int window_id);

// Rolling-validation outputs are NOT flat (unlike the standard pipeline's
// save_standard_flat_outputs): every base directory holds its CSVs under
// csv/ and its PNGs under charts/, matching Python's csv_dir()/charts_dir().
std::filesystem::path csv_dir(const std::filesystem::path& base);
std::filesystem::path charts_dir(const std::filesystem::path& base);

// Per-phase "all windows stitched together" directories — Python's
// backtest_combined_dir() / wf_combined_is_dir() / wf_combined_oos_dir().
std::filesystem::path backtest_combined_dir(const std::string& symbol);
std::filesystem::path wf_combined_dir(const std::string& symbol);
std::filesystem::path wf_combined_is_dir(const std::string& symbol);
std::filesystem::path wf_combined_oos_dir(const std::string& symbol);

// window.json beside each window's outputs — Python's write_window_meta().
// Keys are written in the order given so the file matches Python's field order.
void write_window_meta(const std::filesystem::path& folder,
                        const std::vector<std::pair<std::string, std::string>>& fields);

// One row of summary_by_window.csv — matches Python's metrics_row() core
// columns. "extra" columns Python adds per phase (calendar_start/end,
// signal_days, anchored, is_start/end, oos_start/end) are not carried here —
// window_id/window_start/window_end/period are already enough to locate the
// corresponding window in the run_manifest.
struct WindowSummaryRow {
    std::string symbol;
    int window_id = 0;
    std::chrono::year_month_day window_start;
    std::chrono::year_month_day window_end;
    std::string period;  // "full" | "in_sample" | "out_of_sample"
    core::simulation::BacktestMetrics metrics;
    double net_pnl = 0.0;
    double loss_rate = 0.0;
    double avg_win_pnl = 0.0;
    double avg_loss_pnl = 0.0;
};

// Matches Python's enrich_metrics() + metrics_row(): net_pnl/win_rate/
// loss_rate/avg_win_pnl/avg_loss_pnl computed straight from the trade pnl
// list (win_rate already matches result.metrics.win_rate exactly — same
// formula — so it isn't recomputed, just reused).
WindowSummaryRow make_summary_row(const std::string& symbol, int window_id, std::chrono::year_month_day start,
                                   std::chrono::year_month_day end, const std::string& period,
                                   const core::simulation::BacktestResult& result);

// Portfolio equivalent for the "all symbols combined" summary row — same
// shape, but from a PortfolioBacktestResult's own top-level metrics (every
// symbol's trades pooled together, exactly like the single-symbol version
// pools one symbol's trades).
WindowSummaryRow make_portfolio_summary_row(const std::string& label, int window_id,
                                             std::chrono::year_month_day start, std::chrono::year_month_day end,
                                             const std::string& period,
                                             const core::simulation::PortfolioBacktestResult& result);

// One symbol's slice of a portfolio result — recomputes metrics from scratch
// on the filtered subset (matches Python's metrics_from_trades(sym_trades)
// exactly: total_return/sharpe/profit_factor/final_capital are NOT the same
// as that symbol's contribution to the pooled portfolio numbers above, they
// belong to that symbol's own trade sequence and capital_after path).
WindowSummaryRow make_symbol_slice_summary_row(const std::string& symbol, int window_id,
                                                std::chrono::year_month_day start, std::chrono::year_month_day end,
                                                const std::string& period,
                                                const std::vector<core::simulation::PortfolioTrade>& all_trades);

struct ManifestRow {
    std::string symbol;
    std::string phase;  // "backtest" | "walk_forward"
    int window_id = 0;
    std::string period;
    std::chrono::year_month_day start;
    std::chrono::year_month_day end;
    std::string status;
    int trade_count = 0;
    // Filled in by write_run_manifest at write time (Python stamps it in
    // manifest_row(), but the column is what has to match).
    std::string completed_at;
};

// Keeps each trade of a stitched combined table once. With overlapping
// windows (validation.shift_signals) the same signal is simulated in several
// windows, so a plain concatenation counts it once per window; this keeps the
// copy from the EARLIEST window (the table's rows are in window_id order) and
// drops later windows' copies. A trade is identified by symbol + date +
// entry_time + direction; two trades sharing all four inside the SAME window
// are both kept. Returns the number of rows dropped. Tables missing any of the
// key columns (or window_id) are left untouched (returns 0).
size_t drop_cross_window_duplicates(core::data::Table& table);

void write_summary_by_window(const std::vector<WindowSummaryRow>& rows, const std::filesystem::path& phase_dir);
void write_run_manifest(const std::string& symbol, const std::vector<ManifestRow>& rows);

}  // namespace core::rolling
