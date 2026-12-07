#include "core/simulation/intraday_session.h"

#include <algorithm>
#include <random>
#include <set>
#include <unordered_set>

namespace core::simulation {

const std::unordered_set<std::string> kSkipReasons = {
    "Not filled",
    "No ticks before entry",
    "No ticks after entry",
    "Insufficient margin",
    "No exit signal",
    "Insufficient capital (no leverage)",
    "Stop size not affordable",
    "Missing stoploss or lot size",
    "Invalid stoploss distance",
    "Lot size outside symbol volume bounds",
    "News block",
    "After hard close",
    "Order expired",
};

namespace {

using core::execution::TickArrays;
using core::strategy::TradeSignal;

int64_t parse_iso_datetime_ms(const std::string& iso) {
    using namespace std::chrono;
    const int y = std::stoi(iso.substr(0, 4));
    const unsigned mo = static_cast<unsigned>(std::stoi(iso.substr(5, 2)));
    const unsigned d = static_cast<unsigned>(std::stoi(iso.substr(8, 2)));
    const int hh = std::stoi(iso.substr(11, 2));
    const int mm = std::stoi(iso.substr(14, 2));
    const int ss = std::stoi(iso.substr(17, 2));
    const year_month_day ymd{year{y}, month{mo}, day{d}};
    const int64_t day_ms = duration_cast<milliseconds>(sys_days{ymd}.time_since_epoch()).count();
    return day_ms + (static_cast<int64_t>(hh) * 3600 + mm * 60 + ss) * 1000;
}

int64_t combine_date_time_ms(std::chrono::year_month_day date, const std::string& clock) {
    const int hh = std::stoi(clock.substr(0, 2));
    const int mm = std::stoi(clock.substr(3, 2));
    const int ss = clock.size() >= 8 ? std::stoi(clock.substr(6, 2)) : 0;
    const int64_t day_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::sys_days{date}.time_since_epoch())
            .count();
    return day_ms + (static_cast<int64_t>(hh) * 3600 + mm * 60 + ss) * 1000;
}

bool entry_blocked_by_news(core::news::NewsFilter* news_filter, const std::string& symbol, int64_t entry_ts_ms) {
    if (news_filter == nullptr) return false;
    return news_filter->is_blocked(entry_ts_ms, symbol);
}

const TradeSignal* pick_signal(const std::vector<const TradeSignal*>& knowable, std::chrono::year_month_day trade_date,
                                bool randomize, std::mt19937_64* rng) {
    if (knowable.empty()) return nullptr;
    if (!randomize || rng == nullptr) {
        return *std::min_element(knowable.begin(), knowable.end(), [&](const TradeSignal* a, const TradeSignal* b) {
            return signal_entry_timestamp_ms(*a, trade_date) < signal_entry_timestamp_ms(*b, trade_date);
        });
    }
    std::uniform_int_distribution<size_t> dist(0, knowable.size() - 1);
    return knowable[dist(*rng)];
}

}  // namespace

// When the entry stop order arms (H1 bar time from signal file).
int64_t signal_entry_timestamp_ms(const TradeSignal& sig, std::chrono::year_month_day trade_date) {
    if (sig.metadata.has_value() && !sig.metadata->bar_time.empty()) {
        return parse_iso_datetime_ms(sig.metadata->bar_time);
    }
    if (!sig.entry_rule.start_time.empty()) {
        return combine_date_time_ms(trade_date, sig.entry_rule.start_time);
    }
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::sys_days{trade_date}.time_since_epoch())
        .count();
}

SignalKey signal_key(const TradeSignal& sig) {
    return {sig.metadata.has_value() ? sig.metadata->bar_time : std::string(), sig.direction};
}

TickArrays ticks_from(const TickArrays& ticks, int64_t start_ms) {
    const auto it = std::lower_bound(ticks.ts_ms.begin(), ticks.ts_ms.end(), start_ms);
    const auto start_idx = it - ticks.ts_ms.begin();
    TickArrays out;
    out.ts_ms.assign(ticks.ts_ms.begin() + start_idx, ticks.ts_ms.end());
    out.bid.assign(ticks.bid.begin() + start_idx, ticks.bid.end());
    out.ask.assign(ticks.ask.begin() + start_idx, ticks.ask.end());
    return out;
}

std::vector<bool> mask_from(const std::vector<bool>& mask, const TickArrays& full_ticks, int64_t start_ms) {
    const auto it = std::lower_bound(full_ticks.ts_ms.begin(), full_ticks.ts_ms.end(), start_ms);
    const auto start_idx = it - full_ticks.ts_ms.begin();
    return std::vector<bool>(mask.begin() + start_idx, mask.end());
}

// Earliest signal bar time not yet attempted, at or after flat_after.
std::optional<int64_t> next_arm_time(const std::vector<TradeSignal>& pool, std::chrono::year_month_day trade_date,
                                      std::optional<int64_t> flat_after, const std::set<SignalKey>& attempted) {
    std::optional<int64_t> best;
    for (const auto& sig : pool) {
        if (attempted.contains(signal_key(sig))) continue;
        const int64_t ts = signal_entry_timestamp_ms(sig, trade_date);
        if (flat_after.has_value() && ts < *flat_after) continue;
        if (!best.has_value() || ts < *best) best = ts;
    }
    return best;
}

// Signals that exist in the file by as_of (bar time <= as_of), not yet
// tried, and that can arm after we're flat (bar time >= flat_after).
std::vector<const TradeSignal*> knowable_signals(const std::vector<TradeSignal>& pool,
                                                  std::chrono::year_month_day trade_date, int64_t as_of,
                                                  std::optional<int64_t> flat_after, const std::set<SignalKey>& attempted,
                                                  core::news::NewsFilter* news_filter, const std::string& symbol) {
    std::vector<const TradeSignal*> out;
    for (const auto& sig : pool) {
        if (attempted.contains(signal_key(sig))) continue;
        const int64_t ts = signal_entry_timestamp_ms(sig, trade_date);
        if (ts > as_of) continue;
        if (flat_after.has_value() && ts < *flat_after) continue;
        if (entry_blocked_by_news(news_filter, symbol, ts)) continue;
        out.push_back(&sig);
    }
    return out;
}

std::pair<std::vector<DayTradeResult>, double> run_intraday_trades(
    std::chrono::year_month_day trade_date, const TickArrays& day_ticks, const std::vector<TradeSignal>& candidates,
    const std::string& symbol, const core::data::SymbolSpecs& specs, double capital,
    const core::execution::ExecutionProfile& profile, double commission_per_lot_usd, double leverage,
    const IntradaySessionSettings& settings, core::news::NewsFilter* news_filter,
    const std::vector<bool>* news_blocked, core::strategy::WeeklyTradeBudget* weekly_budget,
    core::news::HolidayFilter* holiday_filter, double lot_size_multiplier) {
    if (candidates.empty()) {
        return {{}, capital};
    }

    if (holiday_filter != nullptr && holiday_filter->is_holiday(trade_date, symbol)) {
        return {{}, capital};
    }

    std::optional<std::mt19937_64> rng;
    if (settings.randomize_daily_signals) {
        // Deliberately NOT a port of Python's random.Random(seed_string) —
        // see signal_provider.h::random_daily_signal_settings. Deterministic
        // within this engine, not cross-checked against Python (unreachable
        // with the current strategy config either way).
        const std::vector<unsigned> seed_data{
            static_cast<unsigned>(settings.random_seed.value_or(0)),
            static_cast<unsigned>(std::hash<std::string>{}(symbol)),
            static_cast<unsigned>(std::chrono::sys_days{trade_date}.time_since_epoch().count())};
        std::seed_seq seed(seed_data.begin(), seed_data.end());
        rng.emplace(seed);
    }

    const int max_signals = settings.max_signals_per_day;
    std::vector<DayTradeResult> results;
    double cash = capital;
    int signals_filled = 0;
    std::optional<int64_t> flat_after;
    std::set<SignalKey> attempted;

    while (signals_filled < max_signals) {
        if (weekly_budget != nullptr && !weekly_budget->can_trade(symbol, trade_date, settings.max_signals_per_week)) {
            break;
        }

        const auto arm_at = next_arm_time(candidates, trade_date, flat_after, attempted);
        if (!arm_at.has_value()) break;

        const auto knowable =
            knowable_signals(candidates, trade_date, *arm_at, flat_after, attempted, news_filter, symbol);
        const TradeSignal* pick = pick_signal(knowable, trade_date, settings.randomize_daily_signals,
                                               rng.has_value() ? &(*rng) : nullptr);
        if (pick == nullptr) break;

        attempted.insert(signal_key(*pick));
        const int64_t entry_ts = signal_entry_timestamp_ms(*pick, trade_date);
        const int64_t tick_start = flat_after.has_value() ? std::max(*flat_after, entry_ts) : entry_ts;

        const auto slice_ticks = ticks_from(day_ticks, tick_start);
        if (slice_ticks.ts_ms.empty()) continue;

        std::optional<std::vector<bool>> slice_news_storage;
        const std::vector<bool>* slice_news = nullptr;
        if (news_blocked != nullptr) {
            slice_news_storage = mask_from(*news_blocked, day_ticks, tick_start);
            slice_news = &(*slice_news_storage);
        }

        auto sim = simulate_trade(slice_ticks, *pick, specs, cash, profile, commission_per_lot_usd, leverage,
                                   slice_news, settings.sim_settings, std::nullopt, false, lot_size_multiplier);

        if (!sim.entry_price.has_value() || (sim.pnl == 0.0 && kSkipReasons.contains(sim.reason))) {
            continue;
        }

        cash += sim.pnl;
        ++signals_filled;
        if (weekly_budget != nullptr) weekly_budget->record_fill(symbol, trade_date);

        DayTradeResult r;
        r.signal = *pick;
        r.pnl = sim.pnl;
        r.reason = sim.reason;
        r.entry = *sim.entry_price;
        r.lot_size = sim.lot_size;
        r.entry_dt_ms = sim.entry_dt_ms;
        r.exit_dt_ms = sim.exit_dt_ms;
        r.capital_after = cash;
        r.commission_usd = sim.commission_usd;
        r.slippage_usd = sim.slippage_usd;
        r.entry_spread = sim.entry_spread;
        r.exit_spread = sim.exit_spread;
        r.spread_cost_usd = sim.spread_cost_usd;
        r.gross_pnl = sim.gross_pnl;
        r.iceberg_slices = sim.iceberg_slices;
        r.iceberg_chunks = sim.iceberg_chunks;
        r.mae_usd = sim.mae_usd;
        r.mfe_usd = sim.mfe_usd;
        r.risk_usd = sim.risk_usd;
        r.open_pnl_path = sim.open_pnl_path;
        results.push_back(std::move(r));

        if (sim.exit_dt_ms.has_value()) {
            flat_after = *sim.exit_dt_ms + 1000;  // + 1 second, matching Python's pd.Timedelta(seconds=1)
        }
    }

    return {results, cash};
}

}  // namespace core::simulation
