// C++ port of core/execution/iceberg_orders.py (Python engine).
// Iceberg entry sizing — split total lots into valid broker volume chunks.
#pragma once

#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace core::execution {

struct IcebergSettings {
    bool enabled = false;
    int num_orders = 1;
    // Ticks between one slice filling and the next one arming (>= 1). A
    // placeholder engine-wide knob for now (config.json's own top-level
    // "iceberg" section, separate from "trading") -- coarser than the real
    // thing, since it delays by tick count rather than by signal-level chunk
    // timing. Superseded once iceberg chunking moves to the signal level
    // (planned, not yet built): each chunk will carry its own delay from the
    // signal file instead of this one shared default.
    int tick_delay = 1;
};

// Merges enable_iceberg / iceberg_num_orders from root + (optional) strategy
// "trading" config (later wins) -- WHETHER iceberg is used, and how many
// slices, is a per-strategy trading decision, same pattern as
// core::execution::get_order_settings. tick_delay is a separate engine-wide
// mechanics knob, not a trading decision, so it's read from its own root
// "iceberg" config section (core::config::get_iceberg_params()) instead --
// a strategy's own "trading" config can still override it via its own
// "tick_delay" key, same later-wins rule as everything else here.
IcebergSettings get_iceberg_settings(const nlohmann::json& root_trading_cfg,
                                      const nlohmann::json& root_iceberg_cfg,
                                      const nlohmann::json* strategy_trading_cfg = nullptr);

// Splits `total_lots` into `num_orders` slices on the symbol volume grid.
// Each slice is >= min_volume, <= max_volume, aligned to volume_step. Slice
// sizes sum to the normalized total (last slice absorbs rounding remainder).
// Returns a single-element vector when splitting is disabled or not possible,
// an empty vector when total_lots normalizes to <= 0.
std::vector<double> split_lots_for_iceberg(double total_lots,
                                            int num_orders,
                                            double min_volume,
                                            double max_volume,
                                            double volume_step,
                                            bool enabled = true);

// "_iceberg" when settings.enabled, else "" -- append to a mode folder name
// ("standard") so an iceberg-enabled run writes to a separate sibling tree
// (e.g. "standard_iceberg") instead of overwriting a normal run's output.
// Independent of core::strategy::coin_flip::mode_suffix() and orthogonal to
// it (both can be appended, in either combination); this exists purely so
// scripts/07_iceberg_comparison.py has two on-disk trees to read -- the CLI run
// itself is unaffected either way. Unlike coin_flip's mode_suffix(), which
// checks one process-wide config toggle directly, this takes an already-
// resolved IcebergSettings because "enabled" depends on which strategy (and
// in principle which symbol) is running, not a single global flag.
std::string iceberg_mode_suffix(const IcebergSettings& settings);

}  // namespace core::execution
