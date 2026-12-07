// Shells out to Python for the plotting half of the "C++ runs the backtest,
// Python draws the charts" split (see trade_csv_writer.h) — every backtest
// CLI calls this automatically right after writing its CSVs, so producing
// charts is not a separate manual step for whoever runs the CLI.
#pragma once

#include <filesystem>
#include <string>

namespace core::reporting {

// --no-charts: skip every python hand-off below, leaving the CSVs untouched.
// Drawing is the largest single cost of a finished run (a portfolio run spends
// more time in matplotlib than in the backtest), so iteration runs that only
// need the numbers can turn it off. Charts can still be produced afterwards by
// running core/reporting/generate_charts.py or core/rolling/generate_rolling_reports.py by
// hand. Set once from main() before any run starts; reads are not synchronised.
void set_charts_enabled(bool enabled);
bool charts_enabled();

// Runs `python core/reporting/generate_charts.py <label> <phase> [--tree <tree>]` (blocking)
// and prints what it's doing either way. Returns true if the script exited 0.
// A failure (e.g. python/matplotlib not on this machine) does not affect the
// CSVs already written — this only draws charts on top of them.
//
// tree is the output sub-folder the run actually wrote its trades.csv to:
// "standard" (default), "standard_coin_flip", "standard_iceberg", or both
// suffixes. Without it the script always read -- and drew into -- "standard",
// so coin-flip / iceberg runs never got their own charts.
bool generate_charts(const std::string& label, const std::string& phase, const std::string& tree = "standard");

// Rolling validation's combined/ directories, which are not under standard/
// and are laid out csv/ + charts/ rather than flat. Reads the stitched
// csv/all_windows.csv this phase already wrote and fills in the phase's
// trades.csv/summary.csv and charts/ — Python's save_phase_main_outputs().
bool generate_combined_charts(const std::filesystem::path& combined_dir, const std::string& label,
                               bool out_of_sample);

// Cross-window overview for one rolling phase, from the summary_by_window.csv
// that phase just wrote — Python's generate_phase_overviews(). phase is
// "backtest" or "walk_forward"; output lands in <phase_dir>/overview/.
bool generate_phase_overview(const std::filesystem::path& phase_dir, const std::string& label,
                              const std::string& phase);

// Every combined-directory chart set and both phase overviews for a finished
// rolling run, in ONE python process. Importing pandas+matplotlib costs ~10s
// per process here, so calling the two functions above once per phase spent
// most of its time on repeated interpreter start-up; this pays that once.
// Call after both phases have written their CSVs.
bool generate_rolling_reports(const std::filesystem::path& rolling_root, const std::string& label);

// core::sizing's stoploss/lot-size sweep charts: heatmaps + the safe-lot
// frontier, drawn from sizing_root's csv/sweep_results.csv. sizing_root is
// {output_root}/{strategy_name}/sizing_optimization/{SYMBOL}/stoploss_lot
// (core::sizing::stoploss_lot_root()).
bool generate_sizing_charts(const std::filesystem::path& sizing_root, const std::string& symbol);

// Same idea, for the breakeven/trailing-stop sweep — drawn from
// breakeven_trailing_root's csv/sweep_results.csv. breakeven_trailing_root is
// {output_root}/{strategy_name}/sizing_optimization/{SYMBOL}/breakeven_trailing
// (core::sizing::breakeven_trailing_root()).
bool generate_breakeven_trailing_charts(const std::filesystem::path& breakeven_trailing_root,
                                         const std::string& symbol);

}  // namespace core::reporting
