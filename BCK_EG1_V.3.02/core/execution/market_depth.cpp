#include "core/execution/market_depth.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "core/execution/margin.h"

namespace core::execution {

namespace {

double lots_per_slice(double threshold, double min_volume) { return std::max(min_volume, threshold * 0.25); }

double read_threshold(const nlohmann::json& cfg) {
    nlohmann::json raw;
    if (cfg.contains("large_lot_threshold") && !cfg["large_lot_threshold"].is_null()) {
        raw = cfg["large_lot_threshold"];
    } else if (cfg.contains("market_depth") && cfg["market_depth"].is_object() &&
               cfg["market_depth"].value("enabled", false)) {
        const auto& nested = cfg["market_depth"];
        if (nested.contains("min_lots")) {
            raw = nested["min_lots"];
        } else {
            raw = nested.value("large_lot_threshold", 0.0);
        }
    } else {
        return 0.0;
    }
    try {
        return std::max(0.0, raw.is_string() ? std::stod(raw.get<std::string>()) : raw.get<double>());
    } catch (...) {
        return 0.0;
    }
}

// Python's round(value, 12) — used here purely to clean up floating-point
// drift between partial-fill slices, not for any business-meaningful
// rounding decision. Python rounds half-to-even; this rounds half-away-from-
// zero. The two only differ when a value lands exactly on a .5 at the 12th
// decimal place, which float subtraction of lot sizes never produces in
// practice, so this is not a meaningful behavioral divergence.
double round12(double value) { return std::round(value * 1e12) / 1e12; }

}  // namespace

std::vector<double> plan_depth_fills(double total_lots, const LargeLotFillSettings& settings, double min_volume,
                                      double max_volume, double volume_step) {
    if (total_lots <= 0.0) {
        return {};
    }

    const double total = normalize_volume(total_lots, min_volume, max_volume, volume_step);
    if (total <= 0.0) {
        return {};
    }

    if (!settings.enabled() || total < settings.threshold) {
        return {total};
    }

    const double touch = normalize_volume(std::min(kLotsAtTouch, total), min_volume, max_volume, volume_step);
    const double per_slice =
        normalize_volume(lots_per_slice(settings.threshold, min_volume), min_volume, max_volume, volume_step);
    if (touch <= 0.0 && per_slice <= 0.0) {
        return {total};
    }

    std::vector<double> parts;
    double remaining = total;

    if (touch >= min_volume && remaining > 0.0) {
        parts.push_back(touch);
        remaining = round12(remaining - touch);
    }

    while (remaining >= min_volume && static_cast<int>(parts.size()) < kMaxPartialFills) {
        const double chunk = normalize_volume(std::min(per_slice, remaining), min_volume, max_volume, volume_step);
        if (chunk < min_volume) {
            break;
        }
        parts.push_back(chunk);
        remaining = round12(remaining - chunk);
    }

    if (remaining >= min_volume && static_cast<int>(parts.size()) < kMaxPartialFills) {
        parts.push_back(normalize_volume(remaining, min_volume, max_volume, volume_step));
    } else if (remaining > std::max(volume_step, 1e-9) && !parts.empty()) {
        const double merged = normalize_volume(parts.back() + remaining, min_volume, max_volume, volume_step);
        if (merged >= min_volume) {
            parts.back() = merged;
        }
    }

    if (parts.size() <= 1) {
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

LargeLotFillSettings get_market_depth_settings(const nlohmann::json& root_iceberg_cfg,
                                                const nlohmann::json* strategy_trading_cfg) {
    double threshold = read_threshold(root_iceberg_cfg);
    if (strategy_trading_cfg != nullptr) {
        const double symbol_threshold = read_threshold(*strategy_trading_cfg);
        if (symbol_threshold > 0.0) {
            threshold = symbol_threshold;
        }
    }
    return LargeLotFillSettings{threshold};
}

}  // namespace core::execution
