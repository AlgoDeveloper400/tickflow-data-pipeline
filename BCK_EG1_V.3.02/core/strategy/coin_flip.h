// Coin-flip baseline: is this strategy actually better than random
// guessing? When config.json's coin_flip_baseline.enabled is true, every
// BUY/SELL signal's direction is replaced with an independent, deterministic
// 50/50 draw before simulation -- the signal parquet/csv files on disk are
// never modified. See config.json's "coin_flip_baseline" comment and
// core/comparison/coin_flip_comparison.py (the Python side that compares a
// real run's output tree against the coin-flip one this produces).
#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "core/strategy/strategy.h"

namespace core::strategy::coin_flip {

// True if config.json's coin_flip_baseline.enabled is true.
bool enabled();

// "_coin_flip" when enabled(), else "" -- append to a mode folder name
// ("standard", "rolling_validation") so a coin-flip run writes to a
// sibling tree (e.g. "standard_coin_flip") instead of overwriting the real
// run's output. Used by scripts/10_single_symbol_backtest_cli.cpp,
// scripts/03_multi_backtest_cli.cpp, and core/rolling/rolling_output.cpp.
std::string mode_suffix();

// No-op if !enabled(). Otherwise, every signal in `signals` with metadata
// present gets an independent, deterministic coin-flip draw (hashed from the
// configured seed + symbol + date + entry_time -- NOT a shared mutable RNG
// stream, since rolling-validation windows simulate in parallel and a shared
// stream would race and make the result depend on scheduling order). Call
// this once, right before a strategy's load_signals() returns its signal
// vector -- see strategies/<name>/signal_provider.cpp.
//
// On a flip: `direction` swaps buy<->sell and `entry_rule.price` is
// re-mirrored around the market price at that row's own entry_time (see
// core/data/price_lookup.h) -- so a breakout stays the same distance from
// the session open, on whichever side the coin flip picked, instead of
// leaving a stop order economically nonsensical (e.g. a "sell stop" left
// above the session open, which isn't a breakdown setup). stoploss_points/
// take_profit_multiplier are left untouched: they're pure magnitudes,
// already recomputed fresh from the real fill price + (possibly flipped)
// direction by core/simulation/simulator.cpp, so nothing to mirror there.
// If the tick lookup for a row's own date/time comes back empty (a data
// gap), that row is left unflipped rather than guessed at.
void apply(std::vector<core::strategy::TradeSignal>& signals);

// The pieces apply() is built from, exposed so the regression suite can test
// the flip logic directly (independent of config.json's enabled/seed):
//  - draw_is_buy(): the pure per-row hash draw. true = this row's coin landed
//    on "buy".
//  - apply_seeded(): apply()'s body with an explicit seed and NO enabled()
//    check -- apply() is exactly `if (enabled()) apply_seeded(signals, seed)`.
bool draw_is_buy(uint64_t seed, const std::string& symbol, std::chrono::year_month_day date,
                  const std::string& entry_time);
void apply_seeded(std::vector<core::strategy::TradeSignal>& signals, uint64_t seed);

}  // namespace core::strategy::coin_flip
