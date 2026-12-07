// Coin-flip baseline check (core/strategy/coin_flip + core/data/price_lookup).
//
//  1. Known-answer vectors for the per-row draw. The expected booleans come
//     from an independent Python implementation of splitmix64 (seed + symbol
//     + date-as-epoch-days + entry_time), not from this C++ code.
//  2. Statistical sanity: the draw is ~50/50 over many rows, and different
//     seeds / symbols give different (independent-looking) draws.
//  3. apply_seeded() semantics on real US30 tick data: a flipped signal swaps
//     direction, its entry price is mirrored around the market price at that
//     row's own entry_time (new = 2*open - old, distance from the open kept,
//     side reversed), stoploss/take-profit/lot fields are untouched; an
//     unflipped signal, a signal with no ticks that day, and a signal missing
//     metadata are all left completely alone; applying twice changes nothing
//     the second time (a flipped row already agrees with its draw).
//  4. price_at_or_after(): the mid price of the first tick at/after the given
//     time, checked against a plain linear scan of the same day's ticks.
#include <chrono>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/config/config_loader.h"
#include "core/data/data_loader.h"
#include "core/data/price_lookup.h"
#include "core/strategy/coin_flip.h"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

namespace {

using core::strategy::TradeSignal;
using testutil::ymd;

TradeSignal make_signal(const std::string& symbol, std::chrono::year_month_day date, const std::string& direction,
                         double entry_price, const std::string& entry_time) {
    TradeSignal s;
    s.date = date;
    s.direction = direction;
    s.entry_rule.type = "stop";
    s.entry_rule.start_time = entry_time;
    s.entry_rule.price = entry_price;
    s.exit_rule.type = "fixed_time";
    s.exit_rule.start_time = "20:00:00";
    s.exit_rule.time = "20:00:00";
    s.stoploss_points = 7.5;
    s.lot_size = 0.4;
    s.take_profit_multiplier = 2.0;
    TradeSignal::Metadata meta;
    meta.symbol = symbol;
    meta.entry_time = entry_time;
    meta.exit_time = "20:00:00";
    meta.bar_time = testutil::to_str(date) + "T" + entry_time;
    meta.signal_direction = direction == "buy" ? "BUY" : "SELL";
    s.metadata = meta;
    return s;
}

// First seed in [0, 500) whose draw for this row equals `want_buy`.
uint64_t find_seed(bool want_buy, const std::string& symbol, std::chrono::year_month_day date,
                    const std::string& entry_time) {
    for (uint64_t seed = 0; seed < 500; ++seed) {
        if (core::strategy::coin_flip::draw_is_buy(seed, symbol, date, entry_time) == want_buy) return seed;
    }
    throw std::runtime_error("no seed found (impossible for a fair hash)");
}

// Independent reference for price_at_or_after: linear scan, mid of the first tick with ts >= target.
std::optional<double> linear_scan_price(const std::string& symbol, std::chrono::year_month_day date, int hh, int mm,
                                         int ss) {
    const auto ticks = core::data::get_day_ticks(symbol, date);
    const int64_t day_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::sys_days{date}.time_since_epoch())
                               .count();
    const int64_t target = day_ms + (static_cast<int64_t>(hh) * 3600 + mm * 60 + ss) * 1000;
    for (const auto& tk : ticks) {
        if (tk.ts_ms >= target) return (tk.bid + tk.ask) / 2.0;
    }
    return std::nullopt;
}

}  // namespace

int run_coin_flip_regression_check() {
    using namespace core::strategy;
    testutil::Suite t("coin_flip", "coin-flip baseline (core/strategy/coin_flip, core/data/price_lookup)");

    // ---- 1. known-answer draw vectors (independent Python splitmix64) ----
    struct Vec {
        uint64_t seed;
        const char* symbol;
        int y, m, d;
        const char* time;
        bool buy;
    };
    // clang-format off
    const std::vector<Vec> vectors = {
        {42, "XAUUSD", 2025, 9, 9, "16:00:00", false}, {42, "XAUUSD", 2025, 8, 19, "15:30:00", true},
        {42, "US30", 2021, 3, 15, "15:30:00", true},   {42, "BTCUSD", 2024, 7, 4, "17:30:00", true},
        {42, "US2000", 1970, 1, 1, "09:00:00", true},  {42, "XAUUSD", 2026, 8, 21, "09:00:00", true},
        {999, "XAUUSD", 2025, 9, 9, "16:00:00", false}, {999, "XAUUSD", 2025, 8, 19, "15:30:00", true},
        {999, "US30", 2021, 3, 15, "15:30:00", true},  {999, "BTCUSD", 2024, 7, 4, "17:30:00", true},
        {999, "US2000", 1970, 1, 1, "09:00:00", false}, {999, "XAUUSD", 2026, 8, 21, "09:00:00", false},
        {0, "XAUUSD", 2025, 9, 9, "16:00:00", true},   {0, "XAUUSD", 2025, 8, 19, "15:30:00", false},
        {0, "US30", 2021, 3, 15, "15:30:00", true},    {0, "BTCUSD", 2024, 7, 4, "17:30:00", true},
        {0, "US2000", 1970, 1, 1, "09:00:00", true},   {0, "XAUUSD", 2026, 8, 21, "09:00:00", false},
        {123456789012ULL, "XAUUSD", 2025, 9, 9, "16:00:00", false}, {123456789012ULL, "XAUUSD", 2025, 8, 19, "15:30:00", false},
        {123456789012ULL, "US30", 2021, 3, 15, "15:30:00", false}, {123456789012ULL, "BTCUSD", 2024, 7, 4, "17:30:00", true},
        {123456789012ULL, "US2000", 1970, 1, 1, "09:00:00", false}, {123456789012ULL, "XAUUSD", 2026, 8, 21, "09:00:00", true},
    };
    // clang-format on
    for (const auto& v : vectors) {
        const bool got = coin_flip::draw_is_buy(v.seed, v.symbol, ymd(v.y, v.m, v.d), v.time);
        t.eq(got, v.buy,
             "draw seed=" + std::to_string(v.seed) + " " + v.symbol + " " + testutil::to_str(ymd(v.y, v.m, v.d)) +
                 " " + v.time);
    }

    // ---- 2. statistical sanity over 800 rows ----
    {
        int buys42 = 0, differ_seed = 0, differ_symbol = 0, rows = 0;
        const std::chrono::sys_days start = std::chrono::sys_days{ymd(2024, 1, 1)};
        for (int i = 0; i < 400; ++i) {
            const std::chrono::year_month_day day{start + std::chrono::days{i}};
            for (const char* time : {"09:00:00", "15:30:00"}) {
                const bool a = coin_flip::draw_is_buy(42, "XAUUSD", day, time);
                const bool b = coin_flip::draw_is_buy(43, "XAUUSD", day, time);
                const bool c = coin_flip::draw_is_buy(42, "US30", day, time);
                t.check(a == coin_flip::draw_is_buy(42, "XAUUSD", day, time), "draw is deterministic for identical input");
                buys42 += a ? 1 : 0;
                differ_seed += (a != b) ? 1 : 0;
                differ_symbol += (a != c) ? 1 : 0;
                ++rows;
            }
        }
        const double buy_frac = static_cast<double>(buys42) / rows;
        const double seed_frac = static_cast<double>(differ_seed) / rows;
        const double sym_frac = static_cast<double>(differ_symbol) / rows;
        t.check(buy_frac > 0.42 && buy_frac < 0.58, "draw is ~50/50 over 800 rows (buy fraction " + std::to_string(buy_frac) + ")");
        t.check(seed_frac > 0.35 && seed_frac < 0.65, "changing the seed changes ~half the draws (" + std::to_string(seed_frac) + ")");
        t.check(sym_frac > 0.35 && sym_frac < 0.65, "different symbols draw independently (" + std::to_string(sym_frac) + ")");
    }

    // ---- 3. apply_seeded() on real US30 ticks ----
    {
        const std::string symbol = "US30";
        const auto date = ymd(2024, 1, 16);
        const std::string time = "15:30:00";
        const auto open = core::data::price_at_or_after(symbol, date, time);
        t.check(open.has_value(), "US30 2024-01-16 15:30 has tick data (fixture)");
        if (open.has_value()) {
            const double old_price = *open + 12.5;  // a BUY breakout 12.5 above the open

            // (a) draw disagrees with the signal -> flipped and mirrored
            const uint64_t flip_seed = find_seed(false, symbol, date, time);  // draw=sell, signal=buy
            std::vector<TradeSignal> sigs = {make_signal(symbol, date, "buy", old_price, time)};
            coin_flip::apply_seeded(sigs, flip_seed);
            const auto& f = sigs[0];
            t.eq(f.direction, std::string("sell"), "flipped: direction buy -> sell");
            t.near(*f.entry_rule.price, 2.0 * *open - old_price, 1e-9, "flipped: entry = 2*open - old");
            t.near(*f.entry_rule.price - *open, -(old_price - *open), 1e-9,
                   "flipped: same distance from the open, opposite side");
            t.check(f.metadata->signal_direction == "SELL (coin-flip)", "flipped: signal_direction tagged");
            t.near(*f.stoploss_points, 7.5, 0, "flipped: stoploss_points untouched (pure magnitude)");
            t.near(*f.lot_size, 0.4, 0, "flipped: lot_size untouched");
            t.near(*f.take_profit_multiplier, 2.0, 0, "flipped: take_profit_multiplier untouched");
            t.eq(f.exit_rule.start_time, std::string("20:00:00"), "flipped: exit rule untouched");

            // (b) idempotent: the flipped row now agrees with its own draw
            coin_flip::apply_seeded(sigs, flip_seed);
            t.eq(sigs[0].direction, std::string("sell"), "second apply: direction unchanged");
            t.near(*sigs[0].entry_rule.price, 2.0 * *open - old_price, 1e-9, "second apply: entry not re-mirrored");

            // (c) draw agrees with the signal -> nothing changes
            const uint64_t keep_seed = find_seed(true, symbol, date, time);  // draw=buy, signal=buy
            std::vector<TradeSignal> keep = {make_signal(symbol, date, "buy", old_price, time)};
            coin_flip::apply_seeded(keep, keep_seed);
            t.eq(keep[0].direction, std::string("buy"), "agreeing draw: direction kept");
            t.near(*keep[0].entry_rule.price, old_price, 0, "agreeing draw: entry price kept");
            t.check(keep[0].metadata->signal_direction == "BUY", "agreeing draw: signal_direction not tagged");

            // (d) a SELL signal whose draw is buy is flipped the other way, mirrored the same way
            const uint64_t buy_seed = find_seed(true, symbol, date, time);
            std::vector<TradeSignal> sell_sig = {make_signal(symbol, date, "sell", *open - 9.0, time)};
            coin_flip::apply_seeded(sell_sig, buy_seed);
            t.eq(sell_sig[0].direction, std::string("buy"), "sell signal flipped to buy");
            t.near(*sell_sig[0].entry_rule.price, *open + 9.0, 1e-9, "sell->buy: entry mirrored above the open");
        }

        // (e) no ticks that day (a Saturday) -> left unflipped even though the draw disagrees
        const auto saturday = ymd(2024, 1, 13);
        t.check(!core::data::price_at_or_after(symbol, saturday, time).has_value(), "no US30 ticks on 2024-01-13 (fixture)");
        const uint64_t sat_seed = find_seed(false, symbol, saturday, time);
        std::vector<TradeSignal> no_ticks = {make_signal(symbol, saturday, "buy", 32000.0, time)};
        coin_flip::apply_seeded(no_ticks, sat_seed);
        t.eq(no_ticks[0].direction, std::string("buy"), "no tick data: direction left alone");
        t.near(*no_ticks[0].entry_rule.price, 32000.0, 0, "no tick data: entry left alone");

        // (f) rows the flip must never touch: no metadata, no entry price, non buy/sell direction
        TradeSignal no_meta = make_signal(symbol, date, "buy", 32000.0, time);
        no_meta.metadata.reset();
        TradeSignal no_price = make_signal(symbol, date, "buy", 32000.0, time);
        no_price.entry_rule.price.reset();
        TradeSignal odd_dir = make_signal(symbol, date, "hold", 32000.0, time);
        std::vector<TradeSignal> untouched = {no_meta, no_price, odd_dir};
        for (uint64_t seed = 0; seed < 5; ++seed) coin_flip::apply_seeded(untouched, seed);
        t.eq(untouched[0].direction, std::string("buy"), "no metadata: untouched");
        t.near(*untouched[0].entry_rule.price, 32000.0, 0, "no metadata: entry untouched");
        t.check(!untouched[1].entry_rule.price.has_value(), "no entry price: untouched");
        t.eq(untouched[1].direction, std::string("buy"), "no entry price: direction untouched");
        t.eq(untouched[2].direction, std::string("hold"), "unrecognized direction: untouched");
    }

    // ---- 3b. across many rows: a flipped row is exactly one whose draw disagrees ----
    {
        std::vector<TradeSignal> many;
        const std::chrono::sys_days start = std::chrono::sys_days{ymd(2024, 1, 16)};
        for (int i = 0; i < 40; ++i) {
            const std::chrono::year_month_day day{start + std::chrono::days{i}};
            many.push_back(make_signal("US30", day, (i % 2 == 0) ? "buy" : "sell", 31000.0 + i, "15:30:00"));
        }
        auto after = many;
        coin_flip::apply_seeded(after, 42);
        int flipped = 0;
        bool consistent = true;
        for (size_t i = 0; i < many.size(); ++i) {
            const bool draw_buy = coin_flip::draw_is_buy(42, "US30", many[i].date, "15:30:00");
            const std::string want_dir = draw_buy ? "buy" : "sell";
            const bool has_ticks = core::data::price_at_or_after("US30", many[i].date, "15:30:00").has_value();
            const bool should_flip = has_ticks && want_dir != many[i].direction;
            const bool did_flip = after[i].direction != many[i].direction;
            consistent = consistent && (should_flip == did_flip);
            if (did_flip) {
                ++flipped;
                consistent = consistent && after[i].direction == want_dir;
            }
        }
        t.check(consistent, "40 rows: a row flips iff it has ticks and its draw disagrees with its direction");
        t.check(flipped > 0, "40 rows: at least one row actually flipped (fixture sanity)");
    }

    // ---- 4. price_at_or_after vs an independent linear scan ----
    {
        struct Probe { const char* symbol; int y, m, d, hh, mm, ss; const char* text; };
        const std::vector<Probe> probes = {
            {"US30", 2024, 1, 16, 15, 30, 0, "15:30:00"}, {"US30", 2024, 1, 16, 9, 0, 0, "09:00:00"},
            {"US30", 2024, 1, 16, 23, 59, 59, "23:59:59"}, {"XAUUSD", 2024, 1, 17, 16, 0, 0, "16:00:00"},
        };
        for (const auto& p : probes) {
            const auto date = ymd(p.y, p.m, p.d);
            const auto want = linear_scan_price(p.symbol, date, p.hh, p.mm, p.ss);
            const auto got = core::data::price_at_or_after(p.symbol, date, p.text);
            const std::string tag = std::string(p.symbol) + " " + p.text;
            t.check(got.has_value() == want.has_value(), tag + ": found/not-found agrees with linear scan");
            if (got.has_value() && want.has_value()) t.near(*got, *want, 1e-12, tag + ": same mid price");
        }
        // fractional seconds are accepted, garbage is rejected loudly (not silently guessed)
        t.check(core::data::price_at_or_after("US30", ymd(2024, 1, 16), "15:30:00.500").has_value(), "HH:MM:SS.mmm accepted");
        bool threw = false;
        try {
            core::data::price_at_or_after("US30", ymd(2024, 1, 16), "15:30");
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        t.check(threw, "malformed clock string throws std::invalid_argument");
    }

    // ---- 5. apply()/mode_suffix() follow the config toggle ----
    {
        t.eq(coin_flip::mode_suffix(), std::string(coin_flip::enabled() ? "_coin_flip" : ""),
             "mode_suffix matches enabled()");
        if (!coin_flip::enabled()) {
            const auto date = ymd(2024, 1, 16);
            std::vector<TradeSignal> sigs;
            for (int i = 0; i < 20; ++i) {
                const std::chrono::year_month_day day{std::chrono::sys_days{date} + std::chrono::days{i}};
                sigs.push_back(make_signal("US30", day, "buy", 31000.0 + i, "15:30:00"));
            }
            auto copy = sigs;
            coin_flip::apply(copy);
            bool same = true;
            for (size_t i = 0; i < sigs.size(); ++i) {
                same = same && copy[i].direction == sigs[i].direction &&
                       *copy[i].entry_rule.price == *sigs[i].entry_rule.price;
            }
            t.check(same, "config disabled: apply() is a complete no-op");
        } else {
            t.note("config coin_flip_baseline.enabled=true: skipping the 'disabled is a no-op' sub-check "
                    "(apply_seeded() above already covers the flip logic itself)");
        }
    }

    return t.finish();
}
