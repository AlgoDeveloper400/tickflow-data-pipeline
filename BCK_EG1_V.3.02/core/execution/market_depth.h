// C++ port of core/execution/market_depth.py (Python engine).
// Large-lot fill model — partial fills only above a single lot threshold.
//
// NOT ported here: get_market_depth_settings() / _strategy_trading_cfg(),
// which read the threshold from the strategy config module — that module
// doesn't exist in the C++ engine yet. Once it does, a caller there can
// construct LargeLotFillSettings{threshold} directly; the fill-planning math
// itself (this file) doesn't need the config system at all.
#pragma once

#include <vector>

#include "nlohmann/json.hpp"

namespace core::execution {

// 0 threshold = disabled (instant fill for all sizes).
struct LargeLotFillSettings {
    double threshold = 0.0;

    bool enabled() const { return threshold > 0.0; }
};

// Reads large_lot_threshold from config.json's root "iceberg" section
// (moved there from "trading" -- it's a partial-fill/order-slicing setting,
// grouped with iceberg's own tick_delay for readability, even though it's a
// separate mechanism iceberg takes priority over) + an optional strategy
// "trading" config override — a symbol-level override only applies if it's
// > 0. Dependency-injected (same pattern as core::execution::get_order_settings)
// rather than reaching into a specific strategy module.
LargeLotFillSettings get_market_depth_settings(const nlohmann::json& root_iceberg_cfg,
                                                const nlohmann::json* strategy_trading_cfg = nullptr);

// Fixed realism constants — not exposed in config (normal lots fill
// instantly), matching the Python engine's module-level constants exactly.
constexpr double kLotsAtTouch = 2.0;
constexpr int kTicksPerSlice = 2;
constexpr double kPriceImpactPerLevelPct = 0.00008;
constexpr int kMaxPartialFills = 40;

// Instant single fill below threshold. Above it: touch + book-walk slices.
// Returns the lot sizes to fill in order; a single-element result means "no
// partial fill needed" (either below threshold, or the split logic couldn't
// produce a valid multi-slice plan and fell back to one fill).
std::vector<double> plan_depth_fills(double total_lots,
                                      const LargeLotFillSettings& settings,
                                      double min_volume,
                                      double max_volume,
                                      double volume_step);

}  // namespace core::execution
