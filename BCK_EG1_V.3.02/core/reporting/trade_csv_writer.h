// CSV output for core::simulation::BacktestResult — the C++ side's half of
// the "C++ runs the backtest, Python draws the charts" split described in
// Python To C++ Migration.txt: this writes trades.csv/summary.csv, then a
// separate Python script (core/reporting/generate_charts.py, ported from the
// Python engine's core/reporting/plotting.py & friends) reads them and
// produces the PNGs. No plotting happens on the C++ side.
#pragma once

#include <chrono>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "core/data/table_writer.h"
#include "core/simulation/engine.h"

namespace core::reporting {

// Rolling validation's per-window "tagged_trades.csv" — the plain trades table
// with Python tag_trades()' window_id/window_start/window_end (and symbol, when
// the result doesn't already carry one) in front, plus any phase-specific extra
// columns appended. Written into csv_out_dir, which is the window's csv/ dir.
void write_tagged_trades_csv(const core::simulation::BacktestResult& result, const std::string& symbol, int window_id,
                              std::chrono::year_month_day window_start, std::chrono::year_month_day window_end,
                              const std::vector<std::pair<std::string, std::string>>& extra,
                              const std::filesystem::path& csv_out_dir);

void write_tagged_portfolio_trades_csv(const core::simulation::PortfolioBacktestResult& result,
                                        const std::string& label, int window_id,
                                        std::chrono::year_month_day window_start,
                                        std::chrono::year_month_day window_end,
                                        const std::vector<std::pair<std::string, std::string>>& extra,
                                        const std::filesystem::path& csv_out_dir);

// Same tagged rows, returned instead of written, so a phase can concatenate
// every window into the stitched combined/csv/all_windows.csv below.
core::data::Table build_tagged_trades_table(const core::simulation::BacktestResult& result, const std::string& symbol,
                                             int window_id, std::chrono::year_month_day window_start,
                                             std::chrono::year_month_day window_end,
                                             const std::vector<std::pair<std::string, std::string>>& extra);

core::data::Table build_tagged_portfolio_trades_table(const core::simulation::PortfolioBacktestResult& result,
                                                       const std::string& label, int window_id,
                                                       std::chrono::year_month_day window_start,
                                                       std::chrono::year_month_day window_end,
                                                       const std::vector<std::pair<std::string, std::string>>& extra);

// Python's save_tagged_trades(): the stitched every-window file.
void write_combined_trades_csv(const core::data::Table& all_windows, const std::filesystem::path& csv_out_dir);

// Writes trades.csv (one row per fill, matching the Python engine's
// trades_df column layout exactly — see engine.py's run_backtest()) and
// summary.csv (one row: the BacktestMetrics) into out_dir. Does nothing if
// result.trades is empty (mirrors Python's save_standard_flat_outputs()
// early-return on an empty trades_df).
void write_backtest_csv(const core::simulation::BacktestResult& result, const std::filesystem::path& out_dir);

// Same as write_backtest_csv, for the shared-account multi-symbol result —
// trades.csv gets a "symbol" column identifying which leg each row belongs to.
void write_portfolio_backtest_csv(const core::simulation::PortfolioBacktestResult& result,
                                   const std::filesystem::path& out_dir);

// Out-of-sample (walk-forward test phase) variants — matches Python's
// save_standard_flat_outputs(..., walk_forward=True): filenames get an
// "_out_of_sample" suffix, and summary.csv gets symbol/test_start/test_end
// columns prepended ahead of the metrics.
void write_backtest_csv_out_of_sample(const core::simulation::BacktestResult& result, const std::string& symbol,
                                       std::chrono::year_month_day test_start, std::chrono::year_month_day test_end,
                                       const std::filesystem::path& out_dir);
void write_portfolio_backtest_csv_out_of_sample(const core::simulation::PortfolioBacktestResult& result,
                                                 const std::string& label, std::chrono::year_month_day test_start,
                                                 std::chrono::year_month_day test_end,
                                                 const std::filesystem::path& out_dir);

}  // namespace core::reporting
