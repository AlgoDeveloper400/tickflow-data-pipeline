// C++ port of core/config/config_loader.py (Python engine).
// Loads config.json once and hands out typed/raw access to its sections.
#pragma once

#include <optional>
#include <string>
#include <vector>
#include "nlohmann/json.hpp"

namespace core::config {

// Mirrors the Python "paths" section: root folders for raw data and outputs,
// shared across every strategy. signal_root is NOT here -- it's strategy-
// specific (each strategies/<name>/config.json has its own), read directly
// by that strategy's own signal_file_io.cpp, never through this struct.
struct Paths {
    std::string tick_root;
    std::string specs_root;
    std::string output_root;
    // Which broker's contract specs to use -- e.g. "FTMO" -- specs_root
    // is now broker-subdivided (specs_root/<broker>/<symbol>/specs.csv), so
    // this selects the subfolder. Set via config.json's paths.broker.
    std::string broker;
};

// Loads config.json on first call and caches it in memory (same singleton
// behaviour as Python's module-level _CONFIG). Pass a path to override the
// default location (<project root>/config.json).
const nlohmann::json& load_config(const std::string& config_path = "");

// Forces a fresh re-read of config.json from disk, replacing the cached
// singleton -- every getter in this file reads through that one cache with
// no caching of its own, so this alone is enough to make every subsequent
// get_paths()/get_strategy_name()/etc. call see whatever changed on disk.
// For a single long-running process that needs to pick up a config.json
// edit made by ITS OWN text-surgery mid-run (e.g. core::pipelines::
// run_full_pipeline() flipping strategy_name / coin_flip_baseline.enabled
// between its steps without restarting the process) -- NOT needed by the
// normal one-shot CLIs, which only ever read config.json once anyway.
// Anything that depends on specs and changes paths.broker (not done by any
// current code) must also call core::data::clear_specs_cache() afterward --
// that cache is keyed by symbol alone and would otherwise still hand back
// the PREVIOUS broker's specs. The tick-data cache (core::data, keyed by
// symbol+year+week) is deliberately NOT touched by this and staying warm
// across a reload is the point.
void reload_config(const std::string& config_path = "");

// Names of the broker folders under `specs_root` (specs_root/<broker>/<symbol>/specs.csv), sorted.
std::vector<std::string> list_known_brokers(const std::string& specs_root);

// Where results go for the selected broker: <parent>/<broker>. If the configured output_root already ends in a
// known broker's folder name (e.g. ".../Backtest Results/Dukascopy") that last component is replaced by the
// selected broker; otherwise the broker is appended. So the shipped ".../Backtest Results/Dukascopy" keeps
// working as is and switching paths.broker to "IC Markets" sends results to ".../Backtest Results/IC Markets"
// instead of mixing them into the Dukascopy folder. Empty broker or empty root -> returned unchanged.
std::string resolve_output_root(const std::string& configured_output_root, const std::string& broker,
                                const std::vector<std::string>& known_brokers);

// Typed accessor for the "paths" section — used by core::data to find files. output_root is the RESOLVED
// per-broker results root (see resolve_output_root), not the raw config value.
Paths get_paths();

// Top-level "strategy_name" — every output path nests under
// {output_root}/{strategy_name}/... so a different strategy's results never
// land in the same folder. Falls back to "default_strategy" if absent.
std::string get_strategy_name();

// Raw accessors for the remaining sections. Returned as nlohmann::json so
// callers can pull whatever fields they need without this module having to
// know about every consumer's fields up front (mirrors the Python functions,
// which just return dicts).
const nlohmann::json& get_trading_params();
const nlohmann::json& get_validation_params();
const nlohmann::json& get_sizing_sweep_params();
const nlohmann::json& get_lot_scaling_params();
const nlohmann::json& get_walk_forward_params();
const nlohmann::json& get_multi_asset_params();
const nlohmann::json& get_monte_carlo_params();
const nlohmann::json& get_coin_flip_baseline_params();
const nlohmann::json& get_iceberg_params();
const nlohmann::json& get_news_params();
const nlohmann::json& get_holiday_params();

// Trades open at least this many hours are NOT closed for news (0 = always
// exit on news). Matches Python's get_news_min_hours_held_before_exit().
double get_news_min_hours_held_before_exit();

// validation.cores: how many rolling-validation windows may run at once.
// Matches Python's get_rolling_validation_cores(). 1 means sequential; the
// value is clamped to at least 1, and callers cap it at the window count.
int get_rolling_validation_cores();

// Round-trip commission per lot in USD, clamped to >= 0. Matches Python's
// get_commission_per_lot_usd().
double get_commission_per_lot_usd();

// Optional cap on NEW trades opened across ALL symbols combined per calendar
// day, from the "multi_asset" section. std::nullopt = unlimited (absent, or
// negative/unparseable). 0 = disabled (no trades). Matches Python's
// get_max_total_signals_per_day().
std::optional<int> get_max_total_signals_per_day();

// "multi_asset.use_priority" — true (default) breaks same-timestamp portfolio
// ties by symbol priority; false uses a fair random tie-break instead.
// Matches Python's get_use_priority().
bool get_use_priority();

}  // namespace core::config
