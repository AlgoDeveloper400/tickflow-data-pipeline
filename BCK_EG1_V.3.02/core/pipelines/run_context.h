// Partial C++ port of core/pipelines/run_context.py (Python engine)
// — only forced_multi_asset_symbols() (used by every
// portfolio-mode CLI: 03_multi_backtest_cli, 04_multi_rolling_validation_cli).
// NOT ported: available_symbols() (scans the tick root directory listing to
// drop symbols with no tick data up front — a symbol with no tick data just
// produces zero trades here instead), multi_asset_symbols() /
// resolve_single_symbol() (interactive single-symbol CLI selection, not
// used by any C++ CLI so far).
#pragma once

#include <string>
#include <vector>

namespace core::pipelines {

// Resolves config.json's multi_asset.symbols minus the exclusion list: the ACTIVE strategy's own top-level
// "exclude_symbols" (strategies/<name>/config.json) when it defines one, else the root multi_asset.exclude_symbols
// (comma-separated, case-insensitive). Prints "Multi-asset mode: dropping
// excluded symbols: ..." to stdout for any symbol actually dropped, matching
// Python's log line. A listed symbol with no signal file for the ACTIVE
// strategy is skipped with a "no signals ... yet, skipping" line (not fatal),
// so a new symbol can be added for one strategy first and light up for the
// others as their signals appear.
std::vector<std::string> forced_multi_asset_symbols();

}  // namespace core::pipelines
