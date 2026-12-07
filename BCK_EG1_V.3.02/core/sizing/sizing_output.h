// Output paths and CSV/JSON writers for core::sizing's stoploss/lot-size
// sweep. Mirrors the csv/ + charts/ split core/rolling/rolling_output.h uses
// (this also produces multiple files per symbol), under its own
// sizing_optimization/{SYMBOL}/ root rather than rolling_validation/{SYMBOL}/.
#pragma once

#include <filesystem>
#include <string>

#include "core/sizing/breakeven_trailing_sweep.h"
#include "core/sizing/sizing_sweep.h"

namespace core::sizing {

// {output_root}/{strategy_name}/sizing_optimization/{SYMBOL} — the per-symbol umbrella folder
// both sweeps below live under (stoploss_lot/ and breakeven_trailing/).
std::filesystem::path sizing_root(const std::string& symbol);

// {output_root}/{strategy_name}/sizing_optimization/{SYMBOL}/stoploss_lot — the stoploss_points
// x lot_size sweep's own named folder, sibling to breakeven_trailing_root()
// below so the two sweeps' outputs are never mixed together in one directory.
std::filesystem::path stoploss_lot_root(const std::string& symbol);

// Writes sweep_config.json at `root` (the ranges/steps actually used, for
// reproducibility — same purpose as rolling's window.json). Pass
// stoploss_lot_root(symbol).
void write_sweep_config(const std::filesystem::path& root, const SizingSweepResult& result,
                         const SizingSweepConfig& sweep_config);

// Writes csv/sweep_results.csv — one row per grid cell.
void write_sweep_results_csv(const std::filesystem::path& root, const SizingSweepResult& result);

// {output_root}/{strategy_name}/sizing_optimization/{SYMBOL}/breakeven_trailing — sibling to
// stoploss_lot_root() above, since this sweep is paired with it (runs at
// that sweep's fixed base stoploss/lot).
std::filesystem::path breakeven_trailing_root(const std::string& symbol);

void write_breakeven_trailing_sweep_config(const std::filesystem::path& root,
                                            const BreakevenTrailingSweepResult& result,
                                            const BreakevenTrailingSweepConfig& sweep_config);

void write_breakeven_trailing_results_csv(const std::filesystem::path& root,
                                           const BreakevenTrailingSweepResult& result);

}  // namespace core::sizing
