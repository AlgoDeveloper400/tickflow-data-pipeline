#include <algorithm>
#include "core/config/config_loader.h"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>

// PROJECT_ROOT_DIR is injected by CMake (see CMakeLists.txt) so config.json
// resolves correctly regardless of the process's current working directory
// (terminal runs from the project root, VS Code launches from build/Release, etc).
#ifndef PROJECT_ROOT_DIR
#define PROJECT_ROOT_DIR "."
#endif

namespace core::config {

namespace {

// Lazily-initialized, cached for the lifetime of the process — same
// singleton behaviour as Python's module-level _CONFIG.
nlohmann::json& cached_config() {
    static nlohmann::json config;
    return config;
}

bool& is_loaded() {
    static bool loaded = false;
    return loaded;
}

// Relative paths in config.json (e.g. "data/ticks") are resolved against the project root, so the
// shipped config works from a fresh clone on any machine; absolute paths are left untouched.
void absolutize(nlohmann::json& section, const char* key) {
    if (!section.is_object() || !section.contains(key) || !section[key].is_string()) return;
    const std::string value = section[key].get<std::string>();
    if (value.empty()) return;
    const std::filesystem::path p(value);
    if (p.is_absolute()) return;
    section[key] = (std::filesystem::path(PROJECT_ROOT_DIR) / p).lexically_normal().generic_string();
}

void absolutize_paths(nlohmann::json& cfg) {
    if (cfg.contains("paths")) {
        for (const char* k : {"tick_root", "specs_root", "output_root", "comparisons_root"}) absolutize(cfg["paths"], k);
    }
    if (cfg.contains("news")) absolutize(cfg["news"], "news_root");
    if (cfg.contains("holidays")) absolutize(cfg["holidays"], "holiday_root");
}

}  // namespace

const nlohmann::json& load_config(const std::string& config_path) {
    if (is_loaded()) {
        return cached_config();
    }

    const std::string path = config_path.empty()
                                  ? std::string(PROJECT_ROOT_DIR) + "/config.json"
                                  : config_path;

    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Config file missing: " + path);
    }

    file >> cached_config();
    absolutize_paths(cached_config());
    is_loaded() = true;
    return cached_config();
}

void reload_config(const std::string& config_path) {
    const std::string path = config_path.empty()
                                  ? std::string(PROJECT_ROOT_DIR) + "/config.json"
                                  : config_path;

    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Config file missing: " + path);
    }

    nlohmann::json fresh;
    file >> fresh;
    absolutize_paths(fresh);
    cached_config() = std::move(fresh);
    is_loaded() = true;
}

std::vector<std::string> list_known_brokers(const std::string& specs_root) {
    std::vector<std::string> out;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(specs_root, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->is_directory(ec)) out.push_back(it->path().filename().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

namespace {
std::string lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}
}  // namespace

std::string resolve_output_root(const std::string& configured_output_root, const std::string& broker,
                                const std::vector<std::string>& known_brokers) {
    if (configured_output_root.empty() || broker.empty()) return configured_output_root;
    std::filesystem::path p(configured_output_root);
    if (!p.has_filename()) p = p.parent_path();  // "C:\x\y\" -> "C:\x\y"
    const std::string last = lower_copy(p.filename().string());
    for (const auto& known : known_brokers) {
        if (lower_copy(known) == last) {
            p = p.parent_path();
            break;
        }
    }
    return (p / broker).string();
}

Paths get_paths() {
    const auto& paths = load_config()["paths"];
    const std::string specs_root = paths.value("specs_root", "");
    const std::string broker = paths.value("broker", "");
    const std::string raw_output = paths.value("output_root", "");

    // get_paths() is called from many threads and many times; the resolved root only depends on these three
    // strings, so remember the last answer instead of listing the specs folder every call.
    static std::mutex mutex;
    static std::string cached_key;
    static std::string cached_value;
    std::string output_root;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        const std::string key = raw_output + '\n' + broker + '\n' + specs_root;
        if (key != cached_key) {
            cached_value = resolve_output_root(raw_output, broker, list_known_brokers(specs_root));
            cached_key = key;
        }
        output_root = cached_value;
    }
    return Paths{
        paths.value("tick_root", ""),
        specs_root,
        output_root,
        broker,
    };
}

std::string get_strategy_name() {
    return load_config().value("strategy_name", std::string("default_strategy"));
}

const nlohmann::json& get_trading_params() { return load_config()["trading"]; }

namespace {
// Optional sections default to an empty object, same as Python's dict.get(key, {}).
const nlohmann::json& get_optional_section(const char* key) {
    static nlohmann::json empty = nlohmann::json::object();
    const auto& cfg = load_config();
    auto it = cfg.find(key);
    return it != cfg.end() ? *it : empty;
}
}  // namespace

const nlohmann::json& get_validation_params() { return get_optional_section("validation"); }
const nlohmann::json& get_sizing_sweep_params() { return get_optional_section("sizing_sweep"); }
const nlohmann::json& get_lot_scaling_params() { return get_optional_section("lot_scaling"); }
const nlohmann::json& get_walk_forward_params() { return get_optional_section("walk_forward"); }

int get_rolling_validation_cores() {
    return std::max(1, get_validation_params().value("cores", 1));
}
const nlohmann::json& get_multi_asset_params() { return get_optional_section("multi_asset"); }
const nlohmann::json& get_monte_carlo_params() { return get_optional_section("monte_carlo"); }
const nlohmann::json& get_coin_flip_baseline_params() { return get_optional_section("coin_flip_baseline"); }
const nlohmann::json& get_iceberg_params() { return get_optional_section("iceberg"); }
const nlohmann::json& get_news_params() { return get_optional_section("news"); }
const nlohmann::json& get_holiday_params() { return get_optional_section("holidays"); }

double get_news_min_hours_held_before_exit() {
    const auto& news = get_news_params();
    try {
        const double raw = news.value("min_hours_held_before_news_exit", 0.0);
        return raw > 0.0 ? raw : 0.0;
    } catch (...) {
        return 0.0;
    }
}

double get_commission_per_lot_usd() {
    const auto& trading = get_trading_params();
    try {
        const double raw = trading.value("commission_per_lot_usd", 0.0);
        return raw > 0.0 ? raw : 0.0;
    } catch (...) {
        return 0.0;
    }
}

std::optional<int> get_max_total_signals_per_day() {
    const auto& ma = get_multi_asset_params();
    const auto it = ma.find("max_total_signals_per_day");
    if (it == ma.end() || it->is_null()) {
        return std::nullopt;
    }
    try {
        const int n = it->is_string() ? std::stoi(it->get<std::string>()) : it->get<int>();
        return n >= 0 ? std::optional<int>(n) : std::nullopt;
    } catch (...) {
        return std::nullopt;
    }
}

bool get_use_priority() { return get_multi_asset_params().value("use_priority", true); }

}  // namespace core::config
