#include "core/simulation/portfolio_sim.h"

#include <algorithm>
#include <map>
#include <random>
#include <set>
#include <unordered_set>

#include "core/config/config_loader.h"
#include "core/execution/iceberg_orders.h"
#include "core/execution/margin.h"
#include "core/execution/market_depth.h"
#include "core/execution/order_settings.h"
#include "core/simulation/intraday_session.h"
#include "core/simulation/simulator.h"
#include "core/strategy/active_strategy.h"

namespace core::simulation {

namespace {

using core::strategy::TradeSignal;
namespace signal_provider = core::strategy;

// pos.exit_dt + 1 second, matching Python's pd.Timestamp(exit_dt) + pd.Timedelta(seconds=1).
void set_flat_after(std::unordered_map<std::string, std::optional<int64_t>>& flat_after, const std::string& symbol,
                     int64_t exit_ts_ms) {
    flat_after[symbol] = exit_ts_ms + 1000;
}

// Matches Python's priority_by_symbol.get(sym, 0) — defaults to 0 (lowest
// priority) for a symbol the caller didn't include in the map.
int priority_of(const std::unordered_map<std::string, int>& priority_by_symbol, const std::string& sym) {
    const auto it = priority_by_symbol.find(sym);
    return it != priority_by_symbol.end() ? it->second : 0;
}

PortfolioDayTrade to_day_trade(const OpenPosition& pos, double capital_after) {
    PortfolioDayTrade t;
    t.signal = pos.signal;
    t.symbol = pos.symbol;
    t.pnl = pos.pnl;
    t.reason = pos.reason;
    t.entry = pos.entry_price;
    t.lot_size = pos.filled_lots;
    t.entry_dt_ms = pos.entry_dt_ms;
    t.exit_dt_ms = pos.exit_dt_ms;
    t.capital_after = capital_after;
    t.commission_usd = pos.commission_usd;
    t.slippage_usd = pos.slippage_usd;
    t.entry_spread = pos.entry_spread;
    t.exit_spread = pos.exit_spread;
    t.spread_cost_usd = pos.spread_cost_usd;
    t.gross_pnl = pos.gross_pnl;
    t.iceberg_slices = pos.iceberg_slices;
    t.iceberg_chunks = pos.iceberg_chunks;
    t.mae_usd = pos.mae_usd;
    t.mfe_usd = pos.mfe_usd;
    t.risk_usd = pos.risk_usd;
    t.open_pnl_path = pos.open_pnl_path;
    return t;
}

// Closes legs whose scheduled exit time is at or before `until_ms`. Returns the updated cash.
double close_due_positions(std::unordered_map<int, OpenPosition>& open_positions, double cash, int64_t until_ms,
                            std::vector<PortfolioDayTrade>& record,
                            std::unordered_map<std::string, std::optional<int64_t>>& flat_after) {
    std::vector<int> due;
    for (const auto& [id, pos] : open_positions) {
        if (pos.exit_dt_ms.has_value() && *pos.exit_dt_ms <= until_ms) due.push_back(id);
    }
    std::sort(due.begin(), due.end(), [&](int a, int b) { return *open_positions.at(a).exit_dt_ms < *open_positions.at(b).exit_dt_ms; });

    for (int id : due) {
        const auto pos = open_positions.at(id);
        open_positions.erase(id);
        cash += pos.pnl;
        set_flat_after(flat_after, pos.symbol, *pos.exit_dt_ms);
        record.push_back(to_day_trade(pos, cash));
    }
    return cash;
}

// Every field simulate_trade() would otherwise look up itself via the
// signal's symbol — resolved once per symbol here, same pattern as
// core::simulation::engine.cpp's single-symbol path.
std::unordered_map<std::string, SimulateTradeSettings> build_sim_settings(const std::vector<std::string>& symbols) {
    const auto& root_trading = core::config::get_trading_params();
    const double news_min_hours = core::config::get_news_min_hours_held_before_exit();

    std::unordered_map<std::string, SimulateTradeSettings> out;
    for (const auto& sym : symbols) {
        const auto& strat_cfg = signal_provider::symbol_trading_cfg(sym);
        SimulateTradeSettings settings;
        settings.order_settings = core::execution::get_order_settings(root_trading, &strat_cfg);
        settings.iceberg_settings = core::execution::get_iceberg_settings(root_trading, core::config::get_iceberg_params(), &strat_cfg);
        settings.depth_settings = core::execution::get_market_depth_settings(core::config::get_iceberg_params(), &strat_cfg);
        settings.news_min_hours_held_before_exit = news_min_hours;
        settings.margin_stop_pct = signal_provider::margin_stop_out_percent(sym);
        out.emplace(sym, std::move(settings));
    }
    return out;
}

}  // namespace

std::pair<std::vector<PortfolioDayTrade>, double> run_portfolio_day(
    std::chrono::year_month_day trade_date, const std::vector<std::string>& symbols,
    const std::unordered_map<std::string, std::vector<TradeSignal>>& signals_by_symbol,
    const std::unordered_map<std::string, core::execution::TickArrays>& ticks_by_symbol,
    const std::unordered_map<std::string, core::data::SymbolSpecs>& specs_by_symbol,
    const std::unordered_map<std::string, int>& priority_by_symbol,
    const std::unordered_map<std::string, TickBounds>& tick_bounds, double cash,
    const core::execution::ExecutionProfile& execution_profile, double commission_per_lot_usd, double leverage,
    const std::unordered_map<std::string, std::vector<bool>>& news_masks, core::news::NewsFilter* news_filter,
    core::strategy::WeeklyTradeBudget* weekly_budget, std::optional<int> max_total_signals_per_day,
    bool use_priority, double lot_size_multiplier) {
    std::unordered_map<std::string, std::vector<TradeSignal>> pool_by_symbol;
    for (const auto& sym : symbols) {
        if (const auto it = signals_by_symbol.find(sym); it != signals_by_symbol.end() && !it->second.empty()) {
            pool_by_symbol.emplace(sym, it->second);
        }
    }
    if (pool_by_symbol.empty()) {
        return {{}, cash};
    }

    // random_daily_signal_settings/margin_stop_out_percent below take
    // symbols[0], not the specific symbol involved — matches Python exactly
    // (a portfolio-wide setting derived from the first configured symbol,
    // not an oversight in this port).
    const auto [randomize, seed] = signal_provider::random_daily_signal_settings(symbols.front());
    std::optional<std::mt19937_64> rng;
    if (randomize) {
        // Deliberately not a port of Python's random.Random(seed_string) —
        // see signal_provider.h::random_daily_signal_settings and
        // intraday_session.cpp's matching note. Unreachable with this
        // engine's only ported strategy config either way.
        const std::vector<unsigned> seed_data{static_cast<unsigned>(seed.value_or(0)),
                                               static_cast<unsigned>(std::chrono::sys_days{trade_date}.time_since_epoch().count())};
        std::seed_seq sseq(seed_data.begin(), seed_data.end());
        rng.emplace(sseq);
    }
    // Only used when use_priority=false, for fair (unbiased) tie-breaks.
    // Matches Python's tie_rng = random.Random() — unseeded, so not
    // reproducible run-to-run in Python either; no cross-engine parity is
    // expected here.
    std::mt19937_64 tie_rng{std::random_device{}()};

    const auto sim_settings_by_symbol = build_sim_settings(symbols);

    std::unordered_map<std::string, std::set<SignalKey>> attempted;
    std::unordered_map<std::string, std::optional<int64_t>> flat_after;
    std::unordered_map<std::string, int> trades_today;
    for (const auto& sym : symbols) {
        attempted[sym] = {};
        flat_after[sym] = std::nullopt;
        trades_today[sym] = 0;
    }
    int total_trades_today = 0;
    std::unordered_map<int, OpenPosition> open_positions;
    std::unordered_set<std::string> open_symbols;
    int next_id = 0;
    std::optional<int64_t> last_ts;
    std::vector<PortfolioDayTrade> record;

    auto on_margin_call = [&](const OpenPosition& pos, int64_t ts_ms, double pnl, const std::string& reason) -> bool {
        cash += pnl;
        open_symbols.erase(pos.symbol);
        set_flat_after(flat_after, pos.symbol, ts_ms);
        OpenPosition closed = pos;
        closed.pnl = pnl;
        closed.reason = reason;
        closed.exit_dt_ms = ts_ms;
        record.push_back(to_day_trade(closed, cash));
        return true;
    };

    while (true) {
        std::optional<int64_t> arm_at;
        for (const auto& sym : symbols) {
            const auto pool_it = pool_by_symbol.find(sym);
            if (pool_it == pool_by_symbol.end()) continue;
            const auto t = next_arm_time(pool_it->second, trade_date, flat_after[sym], attempted[sym]);
            if (!t.has_value()) continue;
            if (!arm_at.has_value() || *t < *arm_at) arm_at = t;
        }

        if (!arm_at.has_value()) {
            if (!open_positions.empty()) {
                int64_t end_ts = *open_positions.begin()->second.exit_dt_ms;
                for (const auto& [id, pos] : open_positions) {
                    if (pos.exit_dt_ms.has_value()) end_ts = std::max(end_ts, *pos.exit_dt_ms);
                }
                cash = close_due_positions(open_positions, cash, end_ts, record, flat_after);
            }
            break;
        }

        if (last_ts.has_value() && !open_positions.empty() && *arm_at > *last_ts) {
            monitor_open_positions(cash, open_positions, specs_by_symbol, *arm_at, tick_bounds,
                                    signal_provider::margin_stop_out_percent(symbols.front()), commission_per_lot_usd,
                                    on_margin_call);
            open_symbols.clear();
            for (const auto& [id, pos] : open_positions) open_symbols.insert(pos.symbol);
        }

        cash = close_due_positions(open_positions, cash, *arm_at, record, flat_after);
        open_symbols.clear();
        for (const auto& [id, pos] : open_positions) open_symbols.insert(pos.symbol);

        std::vector<std::pair<std::string, const TradeSignal*>> knowable;
        for (const auto& sym : symbols) {
            const auto pool_it = pool_by_symbol.find(sym);
            if (pool_it == pool_by_symbol.end()) continue;
            for (const auto* sig :
                 knowable_signals(pool_it->second, trade_date, *arm_at, flat_after[sym], attempted[sym], news_filter, sym)) {
                knowable.emplace_back(sym, sig);
            }
        }

        if (!knowable.empty()) {
            std::string pick_sym;
            const TradeSignal* pick = nullptr;

            if (rng.has_value()) {
                std::uniform_int_distribution<size_t> dist(0, knowable.size() - 1);
                const auto& chosen = knowable[dist(*rng)];
                pick_sym = chosen.first;
                pick = chosen.second;
            } else if (use_priority) {
                const auto* best = &knowable.front();
                for (const auto& kv : knowable) {
                    const auto best_key = std::pair{signal_entry_timestamp_ms(*best->second, trade_date),
                                                     priority_of(priority_by_symbol, best->first)};
                    const auto kv_key = std::pair{signal_entry_timestamp_ms(*kv.second, trade_date),
                                                   priority_of(priority_by_symbol, kv.first)};
                    if (kv_key < best_key) best = &kv;
                }
                pick_sym = best->first;
                pick = best->second;
            } else {
                int64_t earliest = signal_entry_timestamp_ms(*knowable.front().second, trade_date);
                for (const auto& kv : knowable) {
                    earliest = std::min(earliest, signal_entry_timestamp_ms(*kv.second, trade_date));
                }
                std::vector<const std::pair<std::string, const TradeSignal*>*> tied;
                for (const auto& kv : knowable) {
                    if (signal_entry_timestamp_ms(*kv.second, trade_date) == earliest) tied.push_back(&kv);
                }
                if (tied.size() == 1) {
                    pick_sym = tied.front()->first;
                    pick = tied.front()->second;
                } else {
                    std::uniform_int_distribution<size_t> dist(0, tied.size() - 1);
                    const auto* chosen = tied[dist(tie_rng)];
                    pick_sym = chosen->first;
                    pick = chosen->second;
                }
            }

            attempted[pick_sym].insert(signal_key(*pick));

            const bool symbol_free = !open_symbols.contains(pick_sym);
            const bool under_daily_cap = trades_today[pick_sym] < signal_provider::max_trades_per_day(pick_sym);
            const bool under_weekly_cap =
                weekly_budget == nullptr ||
                weekly_budget->can_trade(pick_sym, trade_date, signal_provider::max_trades_per_week(pick_sym));
            const bool under_total_cap =
                !max_total_signals_per_day.has_value() || total_trades_today < *max_total_signals_per_day;

            if (symbol_free && under_daily_cap && under_weekly_cap && under_total_cap) {
                const int64_t entry_ts = signal_entry_timestamp_ms(*pick, trade_date);
                const int64_t tick_start =
                    flat_after[pick_sym].has_value() ? std::max(*flat_after[pick_sym], entry_ts) : entry_ts;

                if (const auto ticks_it = ticks_by_symbol.find(pick_sym); ticks_it != ticks_by_symbol.end()) {
                    const auto& day_ticks = ticks_it->second;
                    const auto slice_ticks = ticks_from(day_ticks, tick_start);
                    if (!slice_ticks.ts_ms.empty()) {
                        const auto& specs = specs_by_symbol.at(pick_sym);
                        double used_margin_book = 0.0;
                        for (const auto& [id, pos] : open_positions) used_margin_book += pos.margin_used;
                        const double equity = book_equity(cash, open_positions, specs_by_symbol, entry_ts, tick_bounds);
                        const double free_margin = equity - used_margin_book;
                        const double requested = pick->lot_size.value_or(0.0);

                        if (requested > 0.0 && free_margin > 0.0) {
                            std::optional<std::vector<bool>> slice_news_storage;
                            const std::vector<bool>* slice_news = nullptr;
                            if (const auto mask_it = news_masks.find(pick_sym); mask_it != news_masks.end()) {
                                slice_news_storage = mask_from(mask_it->second, day_ticks, tick_start);
                                slice_news = &(*slice_news_storage);
                            }

                            const auto sim = simulate_trade(slice_ticks, *pick, specs, equity, execution_profile,
                                                             commission_per_lot_usd, leverage, slice_news,
                                                             sim_settings_by_symbol.at(pick_sym), free_margin, true,
                                                             lot_size_multiplier);

                            if (sim.entry_price.has_value() && !(sim.pnl == 0.0 && kSkipReasons.contains(sim.reason))) {
                                const double margin_used = core::execution::margin_for_position(
                                    specs, sim.lot_size, *sim.entry_price, leverage, /*portfolio_book=*/true);

                                OpenPosition pos;
                                pos.symbol = pick_sym;
                                pos.signal = *pick;
                                pos.direction = pick->direction;
                                pos.entry_price = *sim.entry_price;
                                pos.entry_dt_ms = sim.entry_dt_ms;
                                pos.filled_lots = sim.lot_size;
                                pos.margin_used = margin_used;
                                pos.exit_dt_ms = sim.exit_dt_ms;
                                pos.pnl = sim.pnl;
                                pos.reason = sim.reason;
                                pos.commission_usd = sim.commission_usd;
                                pos.slippage_usd = sim.slippage_usd;
                                pos.entry_spread = sim.entry_spread;
                                pos.exit_spread = sim.exit_spread;
                                pos.spread_cost_usd = sim.spread_cost_usd;
                                pos.gross_pnl = sim.gross_pnl;
                                pos.iceberg_slices = sim.iceberg_slices;
                                pos.iceberg_chunks = sim.iceberg_chunks;
                                pos.mae_usd = sim.mae_usd;
                                pos.mfe_usd = sim.mfe_usd;
                                pos.risk_usd = sim.risk_usd;
                                pos.open_pnl_path = sim.open_pnl_path;

                                ++next_id;
                                open_positions.emplace(next_id, pos);
                                open_symbols.insert(pick_sym);
                                ++trades_today[pick_sym];
                                ++total_trades_today;
                                if (weekly_budget != nullptr) weekly_budget->record_fill(pick_sym, trade_date);
                                last_ts = entry_ts;
                            }
                        }
                    }
                }
            }
        }

        last_ts = last_ts.has_value() ? std::max(*last_ts, *arm_at) : arm_at;
    }

    double running = cash;
    for (const auto& t : record) running -= t.pnl;
    for (auto& t : record) {
        running += t.pnl;
        t.capital_after = running;
    }

    return {record, cash};
}

}  // namespace core::simulation
