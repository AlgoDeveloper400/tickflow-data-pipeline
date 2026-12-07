// Trade-simulation check (core/simulation: run_intraday_trades -> simulate_trade),
// fully hermetic: hand-built ticks, hand-built signals, a zero-slippage/zero-delay
// execution profile and explicit specs/settings -- no signal files, tick files or
// config.json involved, so nothing here can drift when data or config change.
//
// Every expected number is worked out by hand from the engine's documented rules
// (stop-order entry model, per-signal stop distance / take-profit multiplier, both
// directions):
//   BUY  stop order at P : fills at the first tick with ask >= P, price = that ask
//   SELL stop order at P : fills at the first tick with bid <= P, price = that bid
//   stop distance d      : SL = entry -/+ d ; TP = entry +/- d * take_profit_multiplier
//   BUY  exits           : TP when bid >= TP (exit = that bid); SL when bid <= SL (exit = that bid)
//   SELL exits           : TP when ask <= TP (exit = that ask); SL when ask >= SL (exit = that ask)
//   hard close           : first tick at/after exit_time (BUY exits at bid, SELL at ask)
//   pnl = (exit - entry) * lots * point_value - commission_per_lot * lots   (sign flipped for SELL)
// With point_value = 10, commission = 6/lot, 1 lot, stop distance 2, TP multiplier 2 (TP = 4 points):
// a 4.05-point winner nets 4.05*10 - 6 = 34.5.
#include <chrono>
#include <cmath>
#include <string>
#include <vector>

#include "core/data/data_loader.h"
#include "core/execution/execution_quality.h"
#include "core/execution/iceberg_orders.h"
#include "core/execution/market_depth.h"
#include "core/execution/order_settings.h"
#include "core/simulation/intraday_session.h"
#include "nlohmann/json.hpp"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

namespace {

using core::execution::TickArrays;
using core::simulation::DayTradeResult;
using core::strategy::TradeSignal;
using testutil::ymd;

const auto kDate = ymd(2021, 3, 15);

int64_t ms(const char* clock) {
    const int hh = std::stoi(std::string(clock).substr(0, 2));
    const int mm = std::stoi(std::string(clock).substr(3, 2));
    const int ss = std::stoi(std::string(clock).substr(6, 2));
    const int64_t day = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::sys_days{kDate}.time_since_epoch()).count();
    return day + (static_cast<int64_t>(hh) * 3600 + mm * 60 + ss) * 1000;
}

struct Tk {
    const char* time;
    double bid;
    double ask;
};

TickArrays make_ticks(const std::vector<Tk>& rows) {
    TickArrays t;
    for (const auto& r : rows) {
        t.ts_ms.push_back(ms(r.time));
        t.bid.push_back(r.bid);
        t.ask.push_back(r.ask);
    }
    return t;
}

TradeSignal make_signal(const std::string& direction, double stop_price, const char* entry_time,
                         const char* exit_time = "17:00:00", double lots = 1.0, double stop_distance = 2.0,
                         double tp_multiplier = 2.0) {
    TradeSignal s;
    s.date = kDate;
    s.direction = direction;
    s.entry_rule.type = "stop";
    s.entry_rule.start_time = entry_time;
    s.entry_rule.price = stop_price;
    s.exit_rule.type = "fixed_time";
    s.exit_rule.start_time = exit_time;
    s.exit_rule.time = exit_time;
    s.stoploss_points = stop_distance;
    s.lot_size = lots;
    s.take_profit_multiplier = tp_multiplier;
    TradeSignal::Metadata m;
    m.symbol = "TEST";
    m.entry_time = entry_time;
    m.exit_time = exit_time;
    m.bar_time = testutil::to_str(kDate) + "T" + entry_time;
    m.signal_direction = direction == "buy" ? "BUY" : "SELL";
    s.metadata = m;
    return s;
}

core::data::SymbolSpecs make_specs() {
    core::data::SymbolSpecs s;
    s.symbol = "TEST";
    s.volume_min = 0.01;
    s.volume_step = 0.01;
    s.volume_max = 100.0;
    s.point_value = 10.0;   // pnl per 1.0 price move per 1.0 lot
    s.margin_initial = 0.0;  // 0 => no margin logic in play (isolates the fill/exit rules)
    return s;
}

std::pair<std::vector<DayTradeResult>, double> run(const TickArrays& ticks, const std::vector<TradeSignal>& signals,
                                                     int max_per_day = 1, double lot_multiplier = 1.0,
                                                     double capital = 10000.0) {
    using nlohmann::json;
    json strat = json::object();
    strat["order_execution"] = {{"entry_order_type", "stop"}, {"exit_order_type", "stop"}, {"stop_fill_min_delay_ticks", 0}};
    const json root = json::object();

    core::simulation::IntradaySessionSettings settings;
    settings.sim_settings.order_settings = core::execution::get_order_settings(root, &strat);
    settings.sim_settings.iceberg_settings = core::execution::get_iceberg_settings(root, nlohmann::json::object(), &strat);
    settings.sim_settings.depth_settings = core::execution::get_market_depth_settings(root, &strat);
    settings.max_signals_per_day = max_per_day;

    const core::execution::ExecutionProfile profile{"test", 0.0, 0.0, 0.0, 0.0, 0, 0};  // no slippage, no delay
    const auto specs = make_specs();
    return core::simulation::run_intraday_trades(kDate, ticks, signals, "TEST", specs, capital, profile,
                                                   /*commission_per_lot_usd=*/6.0, /*leverage=*/10.0, settings,
                                                   nullptr, nullptr, nullptr, nullptr, lot_multiplier);
}

// A buy stop at 100.0 armed 09:00:00 that fills at ask 100.05 on the 09:00:20 tick.
std::vector<Tk> buy_entry_prefix() {
    return {{"08:59:00", 98.9, 99.1}, {"09:00:00", 99.4, 99.6}, {"09:00:20", 99.85, 100.05}};
}

}  // namespace

int run_intraday_session_regression_check() {
    testutil::Suite t("simulator", "trade simulation, hermetic hand-computed scenarios (core/simulation)");
    constexpr double tol = 1e-9;

    // ---- BUY stop entry -> take profit ----
    {
        auto rows = buy_entry_prefix();
        rows.insert(rows.end(), {{"09:01:00", 101.0, 101.2}, {"09:02:00", 102.9, 103.1}, {"09:03:00", 104.1, 104.3}, {"09:04:00", 105.0, 105.2}});
        const auto [res, cash] = run(make_ticks(rows), {make_signal("buy", 100.0, "09:00:00")});
        t.eq(res.size(), size_t{1}, "buy TP: one trade");
        if (res.size() == 1) {
            const auto& r = res[0];
            t.eq(r.reason, std::string("Take profit"), "buy TP: reason");
            t.near(r.entry, 100.05, tol, "buy TP: filled at the ask of the first tick with ask >= 100 (100.05)");
            t.near(r.pnl, (104.1 - 100.05) * 10.0 - 6.0, tol, "buy TP: exit at bid 104.1 -> 34.5 net");
            t.near(r.gross_pnl, 40.5, tol, "buy TP: gross pnl 40.5");
            t.near(r.commission_usd, 6.0, tol, "buy TP: commission 6/lot x 1 lot");
            t.near(r.lot_size, 1.0, tol, "buy TP: lot size");
            t.eq(*r.entry_dt_ms, ms("09:00:20"), "buy TP: entry timestamp is the fill tick");
            t.eq(*r.exit_dt_ms, ms("09:03:00"), "buy TP: exit timestamp is the TP tick");
            t.near(r.capital_after, 10000.0 + r.pnl, tol, "buy TP: capital_after = capital + pnl");
            t.near(cash, r.capital_after, tol, "buy TP: returned cash equals last capital_after");
        }
    }

    // ---- BUY stop entry -> stop loss ----
    {
        auto rows = buy_entry_prefix();
        rows.insert(rows.end(), {{"09:01:00", 99.0, 99.2}, {"09:02:00", 98.0, 98.2}, {"09:03:00", 97.0, 97.2}});
        const auto [res, cash] = run(make_ticks(rows), {make_signal("buy", 100.0, "09:00:00")});
        t.eq(res.size(), size_t{1}, "buy SL: one trade");
        if (res.size() == 1) {
            const auto& r = res[0];
            t.eq(r.reason, std::string("Stop loss"), "buy SL: reason (SL = 100.05 - 2 = 98.05, hit by bid 98.0)");
            t.near(r.pnl, (98.0 - 100.05) * 10.0 - 6.0, tol, "buy SL: exit at bid 98.0 -> -26.5 net");
            t.eq(*r.exit_dt_ms, ms("09:02:00"), "buy SL: exit on the tick that crossed the stop");
            t.check(r.gross_pnl < 0.0, "buy SL: gross loss");
        }
    }

    // ---- SELL stop entry -> take profit (mirror image) ----
    {
        const std::vector<Tk> rows = {{"08:59:00", 100.9, 101.1}, {"09:00:00", 100.9, 101.1}, {"09:00:20", 99.95, 100.15},
                                       {"09:01:00", 98.0, 98.2},   {"09:02:00", 95.7, 95.9},   {"09:03:00", 95.0, 95.2}};
        const auto [res, cash] = run(make_ticks(rows), {make_signal("sell", 100.0, "09:00:00")});
        t.eq(res.size(), size_t{1}, "sell TP: one trade");
        if (res.size() == 1) {
            const auto& r = res[0];
            t.eq(r.reason, std::string("Take profit"), "sell TP: reason (TP = 99.95 - 4 = 95.95, hit by ask 95.9)");
            t.near(r.entry, 99.95, tol, "sell TP: filled at the BID of the first tick with bid <= 100 (99.95)");
            t.near(r.pnl, (99.95 - 95.9) * 10.0 - 6.0, tol, "sell TP: exit at ask 95.9 -> 34.5 net");
            t.eq(*r.exit_dt_ms, ms("09:02:00"), "sell TP: exit timestamp");
        }
    }

    // ---- SELL stop entry -> stop loss ----
    {
        const std::vector<Tk> rows = {{"09:00:00", 100.9, 101.1}, {"09:00:20", 99.95, 100.15},
                                       {"09:01:00", 101.0, 101.2}, {"09:02:00", 102.0, 102.2}, {"09:03:00", 103.0, 103.2}};
        const auto [res, cash] = run(make_ticks(rows), {make_signal("sell", 100.0, "09:00:00")});
        t.eq(res.size(), size_t{1}, "sell SL: one trade");
        if (res.size() == 1) {
            t.eq(res[0].reason, std::string("Stop loss"), "sell SL: reason (SL = 99.95 + 2 = 101.95, hit by ask 102.2)");
            t.near(res[0].pnl, (99.95 - 102.2) * 10.0 - 6.0, tol, "sell SL: exit at ask 102.2 -> -28.5 net");
        }
    }

    // ---- hold to the hard close ----
    {
        auto rows = buy_entry_prefix();
        rows.insert(rows.end(), {{"09:30:00", 101.5, 101.7}, {"16:59:00", 101.8, 102.0}, {"17:00:00", 101.9, 102.1}, {"17:01:00", 103.0, 103.2}});
        const auto [res, cash] = run(make_ticks(rows), {make_signal("buy", 100.0, "09:00:00")});
        t.eq(res.size(), size_t{1}, "hard close: one trade");
        if (res.size() == 1) {
            t.eq(res[0].reason, std::string("Daily hard close"), "hard close: reason");
            t.near(res[0].pnl, (101.9 - 100.05) * 10.0 - 6.0, tol, "hard close: exit at bid of the first tick >= 17:00:00 -> 12.5 net");
            t.eq(*res[0].exit_dt_ms, ms("17:00:00"), "hard close: exit timestamp is the 17:00:00 tick");
        }
    }

    // ---- entries that must NOT produce a trade ----
    {
        auto rows = buy_entry_prefix();
        rows.push_back({"17:00:00", 101.0, 101.2});
        const auto [never, cash1] = run(make_ticks(rows), {make_signal("buy", 200.0, "09:00:00")});
        t.eq(never.size(), size_t{0}, "stop price never reached: no trade");
        t.near(cash1, 10000.0, 0, "no trade: capital unchanged");

        const auto [late, cash2] = run(make_ticks({{"09:00:00", 98.0, 98.2}, {"17:30:00", 100.1, 100.3}}),
                                        {make_signal("buy", 100.0, "09:00:00")});
        t.eq(late.size(), size_t{0}, "stop reached only after the 17:00 exit time: order expired, no trade");

        const auto [tiny, cash3] = run(make_ticks(buy_entry_prefix()), {make_signal("buy", 100.0, "09:00:00", "17:00:00", 0.005)});
        t.eq(tiny.size(), size_t{0}, "lot size below the symbol minimum: no trade");

        const auto [zero_stop, cash4] = run(make_ticks(buy_entry_prefix()), {make_signal("buy", 100.0, "09:00:00", "17:00:00", 1.0, 0.0)});
        t.eq(zero_stop.size(), size_t{0}, "zero stop distance: rejected, no trade");
    }

    // ---- lot-size multiplier (account-growth lot scaling) ----
    {
        auto rows = buy_entry_prefix();
        rows.insert(rows.end(), {{"09:03:00", 104.1, 104.3}});
        const auto [res, cash] = run(make_ticks(rows), {make_signal("buy", 100.0, "09:00:00")}, 1, /*lot_multiplier=*/2.0);
        t.eq(res.size(), size_t{1}, "lot multiplier 2: one trade");
        if (res.size() == 1) {
            t.near(res[0].lot_size, 2.0, tol, "lot multiplier 2: 1 lot becomes 2 lots");
            t.near(res[0].pnl, (104.1 - 100.05) * 2.0 * 10.0 - 12.0, tol, "lot multiplier 2: gross and commission both double -> 69.0 net");
        }
    }

    // ---- lot scaling stops at the broker's volume_max (make_specs: volume_max = 100) ----
    // The scaled lots may not exceed what the broker allows: they sit AT the cap and the trade is still taken.
    // (Before this was handled the over-cap trade was rejected outright -- the trade silently disappeared.)
    // Huge capital so margin/cash limits play no part and only the cap decides the size.
    {
        auto rows = buy_entry_prefix();
        rows.insert(rows.end(), {{"09:03:00", 104.1, 104.3}});
        const auto ticks = make_ticks(rows);
        constexpr double kBigCapital = 1e12;
        const auto lots_for = [&](double base, double mult) {
            return run(ticks, {make_signal("buy", 100.0, "09:00:00", "17:00:00", base)}, 1, mult, kBigCapital).first;
        };

        const auto below = lots_for(40.0, 2.0);  // 80 < 100: untouched by the cap
        t.eq(below.size(), size_t{1}, "40 lots x2.0 = 80 (under the 100 cap): one trade");
        if (below.size() == 1) t.near(below[0].lot_size, 80.0, tol, "40 lots x2.0 -> 80 lots, cap not involved");

        const auto exact = lots_for(40.0, 2.5);  // 100 == cap
        t.eq(exact.size(), size_t{1}, "40 lots x2.5 = 100 (exactly the cap): one trade");
        if (exact.size() == 1) t.near(exact[0].lot_size, 100.0, tol, "40 lots x2.5 -> exactly 100 lots");

        const auto over = lots_for(40.0, 3.0);  // 120 > 100
        t.eq(over.size(), size_t{1}, "40 lots x3.0 = 120 (over the cap): the trade is still taken, not rejected");
        if (over.size() == 1) {
            t.near(over[0].lot_size, 100.0, tol, "40 lots x3.0 -> capped at the broker's 100 lots");
            t.near(over[0].pnl, (104.1 - 100.05) * 100.0 * 10.0 - 6.0 * 100.0, 1e-9,
                   "capped trade: gross and commission are for 100 lots (4050 - 600 = 3450 net)");
        }

        const auto way_over = lots_for(1.0, 150.0);  // 150 >> 100
        t.eq(way_over.size(), size_t{1}, "1 lot x150 = 150: still one trade");
        if (way_over.size() == 1) t.near(way_over[0].lot_size, 100.0, tol, "1 lot x150 -> capped at 100 lots, no further growth");

        const auto huge = lots_for(1.0, 1e6);
        t.check(huge.size() == 1 && huge[0].lot_size == 100.0, "an enormous multiplier never exceeds the cap");

        // a BASE lot above the cap is a config error: still rejected, and scaling does not rescue it
        t.eq(lots_for(150.0, 1.0).size(), size_t{0}, "base lot 150 (> cap 100): rejected as before");
        t.eq(lots_for(150.0, 2.0).size(), size_t{0}, "base lot 150 x2.0: still rejected (the cap does not silently shrink a base lot)");
    }

    // ---- two signals armed at the SAME time: the first in the list wins (ny1/ny2-style tie) ----
    {
        // Both fill on the first tick: buy stop 100.0 (ask 100.4 >= 100) and sell stop 100.5 (bid 100.2 <= 100.5).
        const std::vector<Tk> rows = {{"09:00:00", 100.2, 100.4}, {"09:00:10", 101.0, 101.2}, {"17:00:00", 101.0, 101.2}};
        const auto ticks = make_ticks(rows);
        const auto sell = make_signal("sell", 100.5, "09:00:00");
        const auto buy = make_signal("buy", 100.0, "09:00:00");

        const auto [sell_first, c1] = run(ticks, {sell, buy});
        t.eq(sell_first.size(), size_t{1}, "tie [sell,buy], max 1/day: one trade");
        if (sell_first.size() == 1) {
            t.eq(sell_first[0].signal.direction, std::string("sell"), "tie [sell,buy]: the FIRST listed signal is taken");
            t.near(sell_first[0].entry, 100.2, tol, "tie [sell,buy]: sell filled at the bid");
        }
        const auto [buy_first, c2] = run(ticks, {buy, sell});
        t.eq(buy_first.size(), size_t{1}, "tie [buy,sell], max 1/day: one trade");
        if (buy_first.size() == 1) {
            t.eq(buy_first[0].signal.direction, std::string("buy"), "tie [buy,sell]: the FIRST listed signal is taken");
            t.near(buy_first[0].entry, 100.4, tol, "tie [buy,sell]: buy filled at the ask");
        }
        // Even with room for 2 trades, the second signal was armed before the first trade closed
        // (17:00), so it can't be taken -- positions never overlap within a symbol.
        const auto [both, c3] = run(ticks, {sell, buy}, /*max_per_day=*/2);
        t.eq(both.size(), size_t{1}, "tie, max 2/day: still one trade (second signal armed while the first was open)");
    }

    // ---- two sequential trades in one day, capital chained ----
    {
        const std::vector<Tk> rows = {{"09:00:00", 99.4, 99.6},   {"09:00:20", 99.85, 100.05}, {"09:01:00", 104.1, 104.3},
                                       {"10:00:00", 104.5, 104.7}, {"10:00:10", 105.05, 105.25}, {"11:00:00", 110.0, 110.2},
                                       {"17:00:00", 110.0, 110.2}};
        const auto ticks = make_ticks(rows);
        const std::vector<TradeSignal> signals = {make_signal("buy", 100.0, "09:00:00"), make_signal("buy", 105.0, "10:00:00")};

        const auto [two, cash] = run(ticks, signals, /*max_per_day=*/2);
        t.eq(two.size(), size_t{2}, "sequential, max 2/day: both trades taken");
        if (two.size() == 2) {
            t.near(two[0].pnl, (104.1 - 100.05) * 10.0 - 6.0, tol, "sequential: trade 1 (TP) 34.5");
            t.near(two[1].entry, 105.25, tol, "sequential: trade 2 filled at the ask 105.25");
            t.near(two[1].pnl, (110.0 - 105.25) * 10.0 - 6.0, tol, "sequential: trade 2 (TP 109.25 hit by bid 110.0) 41.5");
            t.near(two[1].capital_after, two[0].capital_after + two[1].pnl, tol, "sequential: capital chains trade to trade");
            t.check(*two[1].entry_dt_ms >= *two[0].exit_dt_ms, "sequential: trade 2 opens only after trade 1 closed");
            t.near(cash, two[1].capital_after, tol, "sequential: returned cash = final capital");
        }
        const auto [one, cash1] = run(ticks, signals, /*max_per_day=*/1);
        t.eq(one.size(), size_t{1}, "sequential, max 1/day: only the first trade");
    }

    // ---- iceberg tick delay: config.json's top-level "iceberg" section actually gates
    // how many ticks pass before the 2nd slice arms, not just a config value nobody reads ----
    {
        // 2-lot buy stop at 100.0, iceberg_num_orders=2 -> two equal 1.0-lot slices.
        // Slice 1 fills at the arming tick (idx0, ask 100.0). Slice 2 arms
        // tick_delay ticks later: with tick_delay=3 that's idx3 (ask 50.0),
        // NOT idx1 (ask 200.0) -- the two are picked far enough apart that using the
        // wrong tick index is unmistakable in the resulting weighted entry price.
        const std::vector<Tk> rows = {{"09:00:00", 99.8, 100.0}, {"09:00:01", 199.8, 200.0}, {"09:00:02", 249.8, 250.0},
                                       {"09:00:03", 49.8, 50.0}, {"09:00:10", 60.0, 60.2}};
        const auto ticks = make_ticks(rows);
        auto signal = make_signal("buy", 100.0, "09:00:00", "09:00:10", /*lots=*/2.0, /*stop_distance=*/1000.0);

        using nlohmann::json;
        json strat = json::object();
        strat["order_execution"] = {{"entry_order_type", "stop"}, {"exit_order_type", "stop"}, {"stop_fill_min_delay_ticks", 0}};
        strat["enable_iceberg"] = true;
        strat["iceberg_num_orders"] = 2;
        const json root = json::object();
        const json root_iceberg = {{"tick_delay", 3}};  // config.json's own top-level "iceberg" section

        core::simulation::SimulateTradeSettings settings;
        settings.order_settings = core::execution::get_order_settings(root, &strat);
        settings.iceberg_settings = core::execution::get_iceberg_settings(root, root_iceberg, &strat);
        settings.depth_settings = core::execution::get_market_depth_settings(root, &strat);

        const core::execution::ExecutionProfile profile{"test", 0.0, 0.0, 0.0, 0.0, 0, 0};
        const auto specs = make_specs();
        const auto sim = core::simulation::simulate_trade(ticks, signal, specs, /*capital=*/10000.0, profile,
                                                            /*commission_per_lot_usd=*/0.0, /*leverage=*/10.0, nullptr,
                                                            settings);

        t.eq(settings.iceberg_settings.tick_delay, 3, "tick_delay parsed from the root \"iceberg\" config section");
        t.eq(sim.iceberg_slices, 2, "both slices filled");
        t.check(sim.entry_price.has_value(), "trade filled");
        if (sim.entry_price.has_value()) {
            t.near(*sim.entry_price, (100.0 + 50.0) / 2.0, tol,
                   "weighted entry = slice1@idx0(100.0) + slice2@idx3(50.0), tick_delay=3 -- "
                   "would be (100+200)/2=150 if the delay were wrongly ignored (always idx+1)");
        }

        // A strategy's own "tick_delay" in its "trading" config must override
        // the root "iceberg" section's default, same later-wins rule as
        // enable_iceberg/iceberg_num_orders.
        json strat_override = strat;
        strat_override["tick_delay"] = 3;
        const auto overridden = core::execution::get_iceberg_settings(root, json{{"tick_delay", 5}}, &strat_override);
        t.eq(overridden.tick_delay, 3, "a strategy's own tick_delay (3) overrides the root default (5)");
    }

    // ---- iceberg_mode_suffix: the output-folder suffix scripts/07_iceberg_comparison.py
    // relies on to find two separate, non-clobbering trees ----
    {
        core::execution::IcebergSettings off;
        off.enabled = false;
        t.eq(core::execution::iceberg_mode_suffix(off), std::string(""), "iceberg disabled -> no suffix");

        core::execution::IcebergSettings on;
        on.enabled = true;
        t.eq(core::execution::iceberg_mode_suffix(on), std::string("_iceberg"), "iceberg enabled -> \"_iceberg\" suffix");
    }

    // ---- Intra-trade swing (mae_usd / mfe_usd / risk_usd / open_pnl_path) ----
    // Open P&L is marked to bid (long) / ask (short) on every tick the position is open,
    // entry tick through exit tick: BUY = (bid - entry) * lots * 10, SELL = (entry - ask) * lots * 10.
    // risk_usd = stop distance 2.0 * 1 lot * 10 = 20. The 21-point path samples the last tick at or
    // before t0 + span * k / 20; every scenario below spans 09:00:20 -> 09:03:00 = 160 s, i.e. 8 s steps.
    {
        // BUY, entry 100.05 (ask), target 104.05 hit by the 09:03:00 bid 104.10.
        // Marks: 09:00:20 (bid 99.85) -2.0 | 09:01:00 (101.0) +9.5 | 09:02:00 (102.9) +28.5 | 09:03:00 (104.1) +40.5
        auto rows = buy_entry_prefix();
        rows.insert(rows.end(), {{"09:01:00", 101.0, 101.2}, {"09:02:00", 102.9, 103.1}, {"09:03:00", 104.1, 104.3}, {"09:04:00", 105.0, 105.2}});
        const auto [res, cash] = run(make_ticks(rows), {make_signal("buy", 100.0, "09:00:00")});
        t.eq(res.size(), size_t{1}, "swing buy: one trade");
        if (res.size() == 1) {
            const auto& r = res[0];
            t.near(r.pnl, 34.5, tol, "swing buy: pnl still 4.05 x 10 - 6 commission (bookkeeping doesn't touch it)");
            t.near(r.mae_usd, -2.0, tol, "swing buy: worst open P&L is the entry tick (bid below the ask fill)");
            t.near(r.mfe_usd, 40.5, tol, "swing buy: best open P&L is the exit tick");
            t.near(r.risk_usd, 20.0, tol, "swing buy: risk = stop distance 2 x 1 lot x 10");
            t.eq(r.open_pnl_path,
                 std::string("-2.00|-2.00|-2.00|-2.00|-2.00|9.50|9.50|9.50|9.50|9.50|9.50|9.50|9.50|"
                             "28.50|28.50|28.50|28.50|28.50|28.50|28.50|40.50"),
                 "swing buy: 21-point path, step function over the tick marks");
        }
    }
    {
        // SELL, entry 99.95 (bid), stop 101.95 gapped through by the 09:03:00 ask 102.10.
        // Marks: 09:00:20 (ask 100.15) -2.0 | 09:01:00 (99.1) +8.5 | 09:02:00 (101.1) -11.5 | 09:03:00 (102.1) -21.5
        const std::vector<Tk> rows = {{"08:59:00", 100.9, 101.1}, {"09:00:00", 100.4, 100.6}, {"09:00:20", 99.95, 100.15},
                                      {"09:01:00", 98.9, 99.1},   {"09:02:00", 100.9, 101.1}, {"09:03:00", 101.9, 102.1},
                                      {"09:04:00", 101.9, 102.1}};
        const auto [res, cash] = run(make_ticks(rows), {make_signal("sell", 100.0, "09:00:00")});
        t.eq(res.size(), size_t{1}, "swing sell: one trade");
        if (res.size() == 1) {
            const auto& r = res[0];
            t.near(r.mae_usd, -21.5, tol, "swing sell: worst open P&L is the gapped stop tick, past -1R");
            t.near(r.mfe_usd, 8.5, tol, "swing sell: best open P&L is the 09:01:00 dip");
            t.near(r.risk_usd, 20.0, tol, "swing sell: risk = stop distance 2 x 1 lot x 10");
            t.check(r.mae_usd / r.risk_usd < -1.0, "swing sell: the stop gap shows as worse than -1R");
            t.eq(r.open_pnl_path,
                 std::string("-2.00|-2.00|-2.00|-2.00|-2.00|8.50|8.50|8.50|8.50|8.50|8.50|8.50|8.50|"
                             "-11.50|-11.50|-11.50|-11.50|-11.50|-11.50|-11.50|-21.50"),
                 "swing sell: 21-point path, step function over the tick marks");
        }
    }

    return t.finish();
}
