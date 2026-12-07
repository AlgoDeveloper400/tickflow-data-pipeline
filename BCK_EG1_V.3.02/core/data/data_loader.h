// C++ port of core/data/data_loader.py (Python engine).
//
// Tick layout mirrors the Python engine exactly (ISO-week partitions, one
// parquet per ISO week):
//
//     <tick_root>/<symbol>/<iso_year>/week_<iso_year>_W<week:02d>.parquet
//
// Partitions are keyed by ISO calendar week, so the folder is the ISO year,
// NOT the calendar year. ISO week 1 can contain late-December dates of the
// prior calendar year. Always resolve a date's file via its ISO week.
//
// Thread-safety: get_day_ticks()/load_symbol_specs() and
// prefetch_ticks_for_dates() are all safe to call from multiple threads —
// each DuckDB query runs on its own connection, and the specs/week caches
// are mutex-guarded.
#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace core::data {

// One tick: milliseconds since Unix epoch, plus bid/ask. The tick files'
// "Spread" column is intentionally not loaded — the Python loader ignores
// it too.
//
// NOTE: the Python engine calls its equivalent field "_ts_ns" but it is
// actually milliseconds — the source tick data is only millisecond-precision,
// so pandas infers datetime64[ms], and .astype("int64") on that yields
// milliseconds, not nanoseconds, despite the name. ts_ms here is named
// correctly and is numerically identical to Python's _ts_ns values (verified
// against the Python engine directly, e.g. BTCUSD 2017-05-10 -> 129431 rows,
// first tick 1494374400011 both sides).
struct Tick {
    int64_t ts_ms;
    double bid;
    double ask;
};

// Normalized contents of <specs_root>/<symbol>/specs.csv, plus the derived
// point_value field (see pnl_per_price_unit_per_lot below).
struct SymbolSpecs {
    std::string symbol;
    std::string mt5_symbol;
    double point = 0.0;
    double trade_tick_size = 0.0;
    double trade_tick_value = 0.0;
    int digits = 0;
    double spread = 0.0;
    double trade_contract_size = 0.0;
    double volume_min = 0.0;
    double volume_max = 0.0;
    double volume_step = 0.0;
    double swap_long = 0.0;
    double swap_short = 0.0;
    int swap_mode = 0;
    int swap_rollover3days = 0;
    int trade_mode = 0;
    int filling_mode = 0;
    int expiration_mode = 0;
    double margin_initial = 0.0;
    double margin_maintenance = 0.0;
    double margin_hedged = 0.0;
    std::string margin_currency;
    std::string currency_base;
    std::string currency_profit;

    // Profit-currency PnL for a 1.0 price move with 1.0 lot (MT5 contract
    // sizing). Computed by pnl_per_price_unit_per_lot() when the specs are
    // loaded — see the .cpp for the fallback chain.
    double point_value = 0.0;
};

// Profit-currency PnL for a 1.0 price move with 1.0 lot (MT5 contract sizing).
// Prefers trade_contract_size, then falls back to trade_tick_value /
// trade_tick_size, then 1.0. (The Python version also checks for an explicit
// "point_value" column, but specs.csv never contains one in this dataset, so
// that branch is omitted here — see the .cpp comment.)
double pnl_per_price_unit_per_lot(const SymbolSpecs& specs);

// Loads and caches <specs_root>/<symbol>/specs.csv. Throws std::runtime_error
// if the file is missing. use_cache=false forces a re-read from disk.
const SymbolSpecs& load_symbol_specs(const std::string& symbol, bool use_cache = true);

// Clears the specs cache (mirrors Python's clear_caches(), specs half).
void clear_specs_cache();

// Returns ticks for one calendar day. Uses the per-ISO-week cache, so
// repeated calls within the same week only read the parquet file once.
// Returns an empty vector if the day/week has no data on disk, or if `day`
// falls outside the optional [start_date, end_date] window.
std::vector<Tick> get_day_ticks(const std::string& symbol,
                                 std::chrono::year_month_day day,
                                 std::optional<std::chrono::year_month_day> start_date = std::nullopt,
                                 std::optional<std::chrono::year_month_day> end_date = std::nullopt);

// Clears the per-ISO-week tick cache (mirrors Python's clear_tick_cache()).
void clear_tick_cache();

// Clears both caches (mirrors Python's clear_caches()).
void clear_caches();

// Warms the week cache for a batch of dates — one parquet read per distinct
// ISO week, so a backtest run doesn't re-read the same week file per day.
// Weeks already cached are skipped. With parallel=true (default), up to 8
// weeks are read concurrently (matches the Python engine's
// _MAX_PREFETCH_WORKERS thread pool).
void prefetch_ticks_for_dates(const std::string& symbol,
                               const std::vector<std::chrono::year_month_day>& dates,
                               std::optional<std::chrono::year_month_day> start_date = std::nullopt,
                               std::optional<std::chrono::year_month_day> end_date = std::nullopt,
                               bool parallel = true);

// One symbol's share of a multi-symbol prefetch.
struct PrefetchRequest {
    std::string symbol;
    std::vector<std::chrono::year_month_day> dates;
    std::optional<std::chrono::year_month_day> start_date;
    std::optional<std::chrono::year_month_day> end_date;
};

// Warms several symbols' weeks in ONE pool. Calling prefetch_ticks_for_dates
// per symbol instead serialises them — each call only returns once that
// symbol's whole batch is read, so a portfolio run pays the sum of its
// symbols' load times at every year boundary rather than the longest one.
// Pooling every (symbol, week) into a single work queue keeps all workers fed
// across symbol boundaries.
void prefetch_ticks_for_symbols(const std::vector<PrefetchRequest>& requests, bool parallel = true);

// True if the ISO-week parquet file covering `day` exists on disk (doesn't
// check whether that day actually has rows in it — see day_has_ticks).
bool week_tick_file_exists(const std::string& symbol, std::chrono::year_month_day day);

// True if the week file exists AND that specific day has at least one tick.
bool day_has_ticks(const std::string& symbol, std::chrono::year_month_day day);

// Reads only the ISO-week files needed to cover `dates_needed` (or, if not
// given, every day of `year`), clamped to an optional [start_date, end_date]
// window. Returns {trade_date: ticks}, omitting empty days. Prefer
// get_day_ticks() during simulation to avoid loading a full year upfront —
// this is meant for bulk/offline use.
std::map<std::chrono::year_month_day, std::vector<Tick>> load_yearly_ticks_fast(
    const std::string& symbol,
    int year,
    std::optional<std::vector<std::chrono::year_month_day>> dates_needed = std::nullopt,
    std::optional<std::chrono::year_month_day> start_date = std::nullopt,
    std::optional<std::chrono::year_month_day> end_date = std::nullopt);

}  // namespace core::data
