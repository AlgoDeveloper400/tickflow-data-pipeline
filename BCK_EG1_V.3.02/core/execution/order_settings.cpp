#include "core/execution/order_settings.h"

#include <algorithm>
#include <cctype>
#include <format>
#include <sstream>
#include <unordered_set>
#include <vector>

namespace core::execution {

namespace {

std::string to_lower_trim(const std::string& value) {
    size_t start = value.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) {
        return "";
    }
    size_t end = value.find_last_not_of(" \t\n\r");
    std::string trimmed = value.substr(start, end - start + 1);
    std::transform(trimmed.begin(), trimmed.end(), trimmed.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return trimmed;
}

const std::unordered_set<std::string>& valid_order_types() {
    static const std::unordered_set<std::string> set = {"market", "stop", "stop_market",
                                                          "stop_order", "limit", "stop_limit"};
    return set;
}

std::string normalize_type(const std::string& value, const std::string& default_value) {
    std::string key = to_lower_trim(value);
    if (key == "stop_order" || key == "stop_market") {
        key = "stop";
    }
    if (valid_order_types().contains(key) || key == "stop") {
        return key;
    }
    return default_value;
}

}  // namespace

std::string OrderExecutionSettings::normalized_entry_type() const {
    const std::string key = to_lower_trim(entry_order_type);
    if (key == "stop_order" || key == "stop_market") {
        return "stop";
    }
    return key;
}

std::string OrderExecutionSettings::summary() const {
    std::ostringstream out;
    out << "entry=" << normalized_entry_type();

    if (normalized_entry_type() == "stop_limit") {
        if (entry_limit_price.has_value()) {
            out << ", limit_px=" << std::format("{}", *entry_limit_price);
        } else if (entry_limit_offset_points.has_value()) {
            out << ", limit_off=" << std::format("{}", *entry_limit_offset_points);
        }
    }
    if (stop_fill_min_delay_ticks > 0) {
        out << ", stop_delay_ticks=" << stop_fill_min_delay_ticks;
    }
    out << ", exit=" << exit_order_type;
    return out.str();
}

std::optional<OrderRule> build_entry_rule(const OrderExecutionSettings& settings, double stop_price,
                                           const std::string& start_time, const std::string& direction) {
    const std::string order_type = settings.normalized_entry_type();
    OrderRule rule;
    rule.type = order_type;
    rule.start_time = start_time;

    if (order_type == "market") {
        rule.time = start_time;
        return rule;
    }
    if (order_type == "limit" || order_type == "stop") {
        rule.price = stop_price;
        return rule;
    }
    if (order_type == "stop_limit") {
        const double stop_px = stop_price;
        double limit_px;
        if (settings.entry_limit_price.has_value()) {
            limit_px = *settings.entry_limit_price;
        } else if (settings.entry_limit_offset_points.has_value()) {
            const double off = *settings.entry_limit_offset_points;
            limit_px = (direction == "buy") ? stop_px + off : stop_px - off;
        } else {
            limit_px = stop_px;
        }

        if (settings.reject_invalid_stop_limit) {
            if (direction == "buy" && limit_px < stop_px) return std::nullopt;
            if (direction == "sell" && limit_px > stop_px) return std::nullopt;
        }

        rule.stop_price = stop_px;
        rule.limit_price = limit_px;
        return rule;
    }

    rule.price = stop_price;
    return rule;
}

std::optional<OrderRule> build_protective_exit_rule(const OrderExecutionSettings& settings, double stop_price,
                                                      const std::string& start_time,
                                                      const std::string& close_direction) {
    const std::string order_type = normalize_type(settings.exit_order_type, "stop");
    OrderRule rule;
    rule.type = order_type;
    rule.start_time = start_time;

    if (order_type == "market") {
        rule.time = start_time;
        return rule;
    }
    if (order_type == "limit" || order_type == "stop") {
        rule.price = stop_price;
        return rule;
    }
    if (order_type == "stop_limit") {
        const double stop_px = stop_price;
        double limit_px;
        // Matches the Python source exactly: this reuses the ENTRY limit
        // settings (entry_limit_price / entry_limit_offset_points), not a
        // separate exit_limit_* field — there isn't one in the Python engine.
        if (settings.entry_limit_price.has_value()) {
            limit_px = *settings.entry_limit_price;
        } else if (settings.entry_limit_offset_points.has_value()) {
            const double off = *settings.entry_limit_offset_points;
            limit_px = (close_direction == "sell") ? stop_px - off : stop_px + off;
        } else {
            limit_px = stop_px;
        }

        if (settings.reject_invalid_stop_limit) {
            if (close_direction == "buy" && limit_px < stop_px) return std::nullopt;
            if (close_direction == "sell" && limit_px > stop_px) return std::nullopt;
        }

        rule.stop_price = stop_px;
        rule.limit_price = limit_px;
        return rule;
    }

    rule.price = stop_price;
    return rule;
}

namespace {

// Mirrors Python's _pick_order_slice: pulls the order-related keys out of a
// "trading" config section, from both a nested "order_execution" object and
// (as a fallback) flat top-level keys — later fields win, matching dict.update().
nlohmann::json pick_order_slice(const nlohmann::json& cfg) {
    nlohmann::json out = nlohmann::json::object();

    if (cfg.contains("order_execution") && cfg["order_execution"].is_object()) {
        for (const auto& [key, value] : cfg["order_execution"].items()) {
            if (!key.empty() && key[0] == '_') continue;  // "_comment"-style keys
            out[key] = value;
        }
    }

    static const std::vector<std::string> order_keys = {
        "entry_order_type",  "entry_limit_price", "entry_limit_offset_points", "exit_order_type",
        "exit_stop_order_type", "signal_exit_order_type", "stop_fill_min_delay_ticks", "reject_invalid_stop_limit",
    };
    for (const auto& key : order_keys) {
        if (cfg.contains(key) && !cfg[key].is_null()) {
            out[key] = cfg[key];
        }
    }
    return out;
}

std::optional<double> json_to_optional_double(const nlohmann::json& value) {
    if (value.is_null()) {
        return std::nullopt;
    }
    try {
        if (value.is_number()) {
            return value.get<double>();
        }
        if (value.is_string()) {
            return std::stod(value.get<std::string>());
        }
    } catch (...) {
        // falls through to nullopt, matching Python's try/except -> None
    }
    return std::nullopt;
}

}  // namespace

OrderExecutionSettings get_order_settings(const nlohmann::json& root_trading_cfg,
                                           const nlohmann::json* strategy_trading_cfg) {
    nlohmann::json merged = pick_order_slice(root_trading_cfg);
    if (strategy_trading_cfg != nullptr) {
        // Named local, not chained directly onto .items() — nlohmann::json's
        // items() returns a proxy that holds a reference to its object, so
        // calling it on a temporary (as `pick_order_slice(...).items()`)
        // leaves that proxy referencing an already-destroyed json object.
        const nlohmann::json strategy_slice = pick_order_slice(*strategy_trading_cfg);
        for (const auto& [key, value] : strategy_slice.items()) {
            merged[key] = value;
        }
    }

    const std::string entry_raw = merged.value("entry_order_type", std::string("stop"));
    const std::string entry_type = normalize_type(entry_raw, "stop");

    std::string exit_raw;
    if (merged.contains("exit_order_type") && !merged["exit_order_type"].is_null()) {
        exit_raw = merged["exit_order_type"].get<std::string>();
    } else if (merged.contains("exit_stop_order_type") && !merged["exit_stop_order_type"].is_null()) {
        exit_raw = merged["exit_stop_order_type"].get<std::string>();
    } else if (merged.contains("signal_exit_order_type") && !merged["signal_exit_order_type"].is_null()) {
        exit_raw = merged["signal_exit_order_type"].get<std::string>();
    } else {
        exit_raw = "stop";
    }
    const std::string exit_type = normalize_type(exit_raw, "stop");

    const std::optional<double> limit_px =
        merged.contains("entry_limit_price") ? json_to_optional_double(merged["entry_limit_price"]) : std::nullopt;
    const std::optional<double> limit_off = merged.contains("entry_limit_offset_points")
                                                 ? json_to_optional_double(merged["entry_limit_offset_points"])
                                                 : std::nullopt;

    int min_delay = 0;
    if (merged.contains("stop_fill_min_delay_ticks") && !merged["stop_fill_min_delay_ticks"].is_null()) {
        try {
            min_delay = std::max(0, merged["stop_fill_min_delay_ticks"].get<int>());
        } catch (...) {
            min_delay = 0;
        }
    }

    const bool reject_bad = merged.value("reject_invalid_stop_limit", true);

    OrderExecutionSettings settings;
    settings.entry_order_type = entry_type;
    settings.entry_limit_price = limit_px;
    settings.entry_limit_offset_points = limit_off;
    settings.exit_order_type = exit_type;
    settings.stop_fill_min_delay_ticks = min_delay;
    settings.reject_invalid_stop_limit = reject_bad;
    return settings;
}

}  // namespace core::execution
