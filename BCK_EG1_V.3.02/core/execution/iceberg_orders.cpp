#include "core/execution/iceberg_orders.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "core/execution/margin.h"

namespace core::execution {

std::vector<double> split_lots_for_iceberg(double total_lots, int num_orders, double min_volume, double max_volume,
                                            double volume_step, bool enabled) {
    if (total_lots <= 0.0) {
        return {};
    }

    const double total = normalize_volume(total_lots, min_volume, max_volume, volume_step);
    if (total <= 0.0) {
        return {};
    }

    if (!enabled || num_orders <= 1) {
        return {total};
    }

    int n = std::max(2, num_orders);

    if (min_volume > 0.0) {
        const int max_slices = static_cast<int>(std::floor((total + 1e-12) / min_volume));
        if (max_slices < 2) {
            return {total};
        }
        n = std::min(n, max_slices);
    }

    if (max_volume > 0.0 && total > max_volume + 1e-12) {
        const int min_slices = static_cast<int>(std::ceil((total - 1e-12) / max_volume));
        n = std::max(n, min_slices);
    }

    double slice_size = volume_step > 0.0 ? round_volume(total / n, volume_step) : total / n;
    if (slice_size < min_volume) {
        return {total};
    }
    if (max_volume > 0.0 && slice_size > max_volume + 1e-12) {
        slice_size = normalize_volume(max_volume, min_volume, max_volume, volume_step);
    }

    std::vector<double> parts(n - 1, slice_size);
    double last = total - std::accumulate(parts.begin(), parts.end(), 0.0);
    if (volume_step > 0.0) {
        last = std::round(last / volume_step) * volume_step;
    }
    last = normalize_volume(last, min_volume, max_volume, volume_step);

    if (last < min_volume) {
        return split_lots_for_iceberg(total, n - 1, min_volume, max_volume, volume_step, true);
    }
    parts.push_back(last);

    if (max_volume > 0.0 && std::any_of(parts.begin(), parts.end(), [&](double p) { return p > max_volume + 1e-12; })) {
        return {total};
    }

    const double sum = std::accumulate(parts.begin(), parts.end(), 0.0);
    if (std::abs(sum - total) > std::max(volume_step, 1e-9)) {
        const double sum_without_last = sum - parts.back();
        parts.back() = normalize_volume(total - sum_without_last, min_volume, max_volume, volume_step);
        if (parts.back() < min_volume) {
            return {total};
        }
    }

    return parts;
}

namespace {
void merge_iceberg_keys(nlohmann::json& merged, const nlohmann::json& cfg) {
    for (const char* key : {"enable_iceberg", "iceberg_num_orders"}) {
        if (cfg.contains(key) && !cfg[key].is_null()) {
            merged[key] = cfg[key];
        }
    }
}
}  // namespace

IcebergSettings get_iceberg_settings(const nlohmann::json& root_trading_cfg,
                                      const nlohmann::json& root_iceberg_cfg,
                                      const nlohmann::json* strategy_trading_cfg) {
    nlohmann::json merged = nlohmann::json::object();
    merge_iceberg_keys(merged, root_trading_cfg);
    if (strategy_trading_cfg != nullptr) {
        merge_iceberg_keys(merged, *strategy_trading_cfg);
    }

    const bool enabled = merged.value("enable_iceberg", false);
    int num = 1;
    try {
        if (merged.contains("iceberg_num_orders") && !merged["iceberg_num_orders"].is_null()) {
            num = merged["iceberg_num_orders"].get<int>();
            if (num == 0) num = 1;  // Python's `x or 1` treats 0 as falsy
        }
    } catch (...) {
        num = 1;
    }

    // tick_delay: not a trading decision like the two above -- its own root
    // "iceberg" config section, with an optional per-strategy "trading"
    // override (later wins), same rule as everywhere else.
    int tick_delay = root_iceberg_cfg.value("tick_delay", 1);
    if (strategy_trading_cfg != nullptr && strategy_trading_cfg->contains("tick_delay") &&
        !(*strategy_trading_cfg)["tick_delay"].is_null()) {
        try {
            tick_delay = strategy_trading_cfg->at("tick_delay").get<int>();
        } catch (...) {
        }
    }
    return IcebergSettings{enabled, std::max(1, num), std::max(1, tick_delay)};
}

std::string iceberg_mode_suffix(const IcebergSettings& settings) { return settings.enabled ? "_iceberg" : ""; }

}  // namespace core::execution
