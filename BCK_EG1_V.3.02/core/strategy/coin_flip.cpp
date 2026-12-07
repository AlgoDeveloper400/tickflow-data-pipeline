#include "core/strategy/coin_flip.h"

#include <cstdint>

#include "core/config/config_loader.h"
#include "core/data/price_lookup.h"

namespace core::strategy::coin_flip {

namespace {

// splitmix64 -- fast, well-distributed, fully deterministic given the same
// input. Used here purely as a hash mixer (not a stream generator), so each
// signal row's coin flip is computed independently of every other row and
// of execution order -- safe to call from parallel rolling-validation
// windows without any shared/mutable RNG state.
uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

uint64_t mix_string(uint64_t h, const std::string& s) {
    for (unsigned char c : s) {
        h = splitmix64(h ^ static_cast<uint64_t>(c));
    }
    return h;
}

uint64_t configured_seed() {
    const auto& cfg = core::config::get_coin_flip_baseline_params();
    if (cfg.contains("seed") && !cfg["seed"].is_null()) {
        try {
            return static_cast<uint64_t>(cfg["seed"].get<int64_t>());
        } catch (...) {
        }
    }
    return 42;  // matches config.json's own documented default
}

}  // namespace

// True = coin flip landed on "buy" for this exact (seed, symbol, date,
// entry_time). Deterministic and independent per row by construction.
bool draw_is_buy(uint64_t seed, const std::string& symbol, std::chrono::year_month_day date,
                  const std::string& entry_time) {
    uint64_t h = seed;
    h = mix_string(h, symbol);
    h = splitmix64(h ^ static_cast<uint64_t>(std::chrono::sys_days{date}.time_since_epoch().count()));
    h = mix_string(h, entry_time);
    h = splitmix64(h);
    return (h & 1ULL) == 0ULL;
}

bool enabled() { return core::config::get_coin_flip_baseline_params().value("enabled", false); }

std::string mode_suffix() { return enabled() ? "_coin_flip" : ""; }

void apply(std::vector<core::strategy::TradeSignal>& signals) {
    if (!enabled()) {
        return;
    }
    apply_seeded(signals, configured_seed());
}

void apply_seeded(std::vector<core::strategy::TradeSignal>& signals, uint64_t seed) {
    for (auto& signal : signals) {
        if (!signal.metadata.has_value()) continue;
        if (signal.direction != "buy" && signal.direction != "sell") continue;
        if (!signal.entry_rule.price.has_value()) continue;  // not a stop/limit entry -- nothing to mirror safely

        const std::string& symbol = signal.metadata->symbol;
        const std::string& entry_time = signal.metadata->entry_time;

        const std::string new_direction = draw_is_buy(seed, symbol, signal.date, entry_time) ? "buy" : "sell";
        if (new_direction == signal.direction) continue;  // draw agrees with the real signal -- nothing to flip

        const auto window_open = core::data::price_at_or_after(symbol, signal.date, entry_time);
        if (!window_open.has_value()) continue;  // no tick data that day -- leave unflipped rather than guess

        const double old_price = *signal.entry_rule.price;
        signal.entry_rule.price = 2.0 * (*window_open) - old_price;
        signal.direction = new_direction;
        signal.metadata->signal_direction = (new_direction == "buy" ? "BUY" : "SELL") + std::string(" (coin-flip)");
    }
}

}  // namespace core::strategy::coin_flip
