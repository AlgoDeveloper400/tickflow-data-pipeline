// C++ port of core/rolling/rolling_pipeline.py's run_rolling_validation_symbol()
// and run_rolling_validation_portfolio() (Python engine).
//
// Feature parity with the Python original: the two-phase window loop, each
// window's csv/ outputs + window.json, per-phase summary_by_window.csv, the
// stitched combined/ directories, run_manifest.csv, and multi-threaded window
// execution bounded by config.json's validation.cores (Python's
// ThreadPoolExecutor / get_rolling_validation_cores()).
//
// Charts and the cross-window overviews are drawn afterwards by
// core/rolling/generate_rolling_reports.py, in one python process — see
// core/reporting/chart_trigger.h.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace core::rolling {

std::filesystem::path run_rolling_validation_symbol(const std::string& symbol);

// Shared-account portfolio version — the C++ equivalent of Python's
// run_rolling_validation_portfolio(). Same v1 simplifications as the
// single-symbol version (sequential, no combined-CSV stitching, no diagrams).
// Each symbol gets its own window schedule (window counts can differ); a
// window index only runs for the symbols that actually have a window there
// (matches Python's _portfolio_jobs() exactly — a symbol with fewer windows
// just stops contributing once its schedule runs out).
std::filesystem::path run_rolling_validation_portfolio(const std::vector<std::string>& symbols,
                                                        const std::string& label = "MULTI_ROLLING_VALIDATION");

}  // namespace core::rolling
