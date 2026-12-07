#include "core/pipelines/run_context.h"

#include <algorithm>
#include <cctype>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <stdexcept>

#include "core/config/config_loader.h"
#include "core/strategy/active_strategy.h"

// Injected by CMake (configure_engine_target) so strategy configs resolve from any working directory.
#ifndef PROJECT_ROOT_DIR
#define PROJECT_ROOT_DIR "."
#endif

namespace core::pipelines {

namespace {

std::string to_upper_trim(std::string s) {
    size_t start = s.find_first_not_of(" \t\n\r");
    size_t end = s.find_last_not_of(" \t\n\r");
    if (start == std::string::npos) return "";
    s = s.substr(start, end - start + 1);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return s;
}

std::set<std::string> parse_symbol_list(const nlohmann::json& raw) {
    std::set<std::string> out;
    if (raw.is_null()) return out;
    if (raw.is_string()) {
        std::string s = raw.get<std::string>();
        size_t pos = 0;
        while (pos <= s.size()) {
            const size_t comma = s.find(',', pos);
            const std::string part =
                to_upper_trim(s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
            if (!part.empty()) out.insert(part);
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else if (raw.is_array()) {
        for (const auto& v : raw) {
            const std::string part = to_upper_trim(v.get<std::string>());
            if (!part.empty()) out.insert(part);
        }
    }
    return out;
}


// The ACTIVE strategy's own exclusion list: a top-level "exclude_symbols" in strategies/<name>/config.json (a
// comma-separated string or an array). Present -- even empty -- it REPLACES the root multi_asset.exclude_symbols for
// this strategy, so each strategy carries its own list and nothing has to be edited between runs of different
// strategies. nullopt = the strategy defines none, so the root list is the fallback.
std::optional<nlohmann::json> strategy_exclude_symbols_raw() {
    const auto path = std::filesystem::path(PROJECT_ROOT_DIR) / "strategies" / core::config::get_strategy_name() / "config.json";
    std::ifstream f(path);
    if (!f.is_open()) return std::nullopt;
    nlohmann::json cfg;
    try {
        f >> cfg;
    } catch (...) {
        return std::nullopt;
    }
    if (cfg.is_object() && cfg.contains("exclude_symbols") && !cfg["exclude_symbols"].is_null()) return cfg["exclude_symbols"];
    return std::nullopt;
}

}  // namespace

std::vector<std::string> forced_multi_asset_symbols() {
    const auto& ma = core::config::get_multi_asset_params();
    std::vector<std::string> symbols;
    if (ma.contains("symbols") && ma["symbols"].is_array()) {
        for (const auto& v : ma["symbols"]) symbols.push_back(v.get<std::string>());
    }

    const auto own_list = strategy_exclude_symbols_raw();
    const auto excluded = parse_symbol_list(own_list ? *own_list : ma.value("exclude_symbols", nlohmann::json(nullptr)));
    if (!excluded.empty()) {
        std::vector<std::string> dropped;
        std::vector<std::string> kept;
        for (const auto& s : symbols) {
            if (excluded.contains(to_upper_trim(s))) {
                dropped.push_back(s);
            } else {
                kept.push_back(s);
            }
        }
        if (!dropped.empty()) {
            std::cout << "Multi-asset mode: dropping excluded symbols (" << (own_list ? core::config::get_strategy_name() + "'s own list" : std::string("root list")) << "):";
            for (const auto& s : dropped) std::cout << " " << s;
            std::cout << "\n";
        }
        symbols = kept;
    }

    // A symbol listed in config.json but with no signal file for the ACTIVE strategy is skipped with a
    // warning, not fatal: the symbol list is shared by every strategy, and a new symbol usually gets
    // its signals one strategy at a time (V2 first, the others once their models are trained). It lights
    // up for a strategy automatically as soon as that strategy's signal file exists.
    std::vector<std::string> with_signals;
    std::vector<std::string> skipped;
    for (const auto& s : symbols) {
        bool has_signals = false;
        try {
            has_signals = !core::strategy::get_signal_years(s).empty();
        } catch (const std::exception&) {
            has_signals = false;
        }
        (has_signals ? with_signals : skipped).push_back(s);
    }
    if (!skipped.empty()) {
        std::cout << "Multi-asset mode: no signals for '" << core::config::get_strategy_name()
                  << "' yet, skipping:";
        for (const auto& s : skipped) std::cout << " " << s;
        std::cout << "\n";
    }

    // The selected broker (paths.broker) must exist, and each symbol needs that broker's own specs.csv
    // (specs_root/<broker>/<symbol>/specs.csv). A symbol the broker has no spec file for is skipped LOUDLY --
    // the basket silently changing would make broker-vs-broker results look comparable when they are not.
    const auto paths = core::config::get_paths();
    const std::filesystem::path broker_dir = std::filesystem::path(paths.specs_root) / paths.broker;
    if (paths.broker.empty() || !std::filesystem::is_directory(broker_dir)) {
        std::string available;
        for (const auto& b : core::config::list_known_brokers(paths.specs_root)) available += (available.empty() ? "" : ", ") + b;
        const std::string msg = "config.json paths.broker is '" + paths.broker + "' but there is no spec folder " +
                                broker_dir.string() + ". Available brokers: " + (available.empty() ? "(none found)" : available);
        std::cerr << "ERROR: " << msg << "\n";
        throw std::runtime_error(msg);
    }
    std::vector<std::string> usable;
    std::vector<std::string> no_specs;
    for (const auto& s : with_signals) {
        (std::filesystem::exists(broker_dir / s / "specs.csv") ? usable : no_specs).push_back(s);
    }
    std::cout << "Broker: " << paths.broker << " (symbol specs from " << broker_dir.string() << ")\n";
    if (!no_specs.empty()) {
        std::cout << "\n!! WARNING: broker '" << paths.broker << "' has NO symbol specs for:";
        for (const auto& s : no_specs) std::cout << " " << s;
        std::cout << "\n!!   -> skipped for this run, so this basket differs from a run on a broker that has them.\n"
                  << "!!   To include one, add " << (broker_dir / "<SYMBOL>" / "specs.csv").string()
                  << " (folder = OUR symbol name; the broker's own name for it goes in the mt5_symbol column).\n\n";
    }
    return usable;
}

}  // namespace core::pipelines
