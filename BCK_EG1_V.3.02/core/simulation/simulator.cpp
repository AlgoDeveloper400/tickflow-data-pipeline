#include "core/simulation/simulator.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "core/execution/commission.h"
#include "core/execution/margin.h"
#include "core/strategy/signal_file_exits.h"

namespace core::simulation {

namespace {

using core::data::SymbolSpecs;
using core::execution::apply_price_slippage;
using core::execution::ExecutionProfile;
using core::execution::FillResult;
using core::execution::OrderExecutionSettings;
using core::execution::sample_entry_delay_ticks;
using core::execution::sample_exit_delay_ticks;
using core::execution::shift_index_with_delay;
using core::execution::TickArrays;
using core::strategy::TradeSignal;

constexpr double kCashCapitalFraction = 0.95;
constexpr const char* kDailyHardCloseReason = "Daily hard close";

// "HH:MM:SS" + a date -> milliseconds since Unix epoch.
int64_t combine_date_time_ms(std::chrono::year_month_day date, const std::string& clock) {
    const int hh = std::stoi(clock.substr(0, 2));
    const int mm = std::stoi(clock.substr(3, 2));
    const int ss = std::stoi(clock.substr(6, 2));
    const int64_t day_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::sys_days{date}.time_since_epoch())
            .count();
    return day_ms + (static_cast<int64_t>(hh) * 3600 + mm * 60 + ss) * 1000;
}

std::optional<int64_t> apply_exit_rule(const TradeSignal& signal) {
    if (signal.exit_rule.type == "fixed_time") {
        const std::string time_str = signal.exit_rule.time.value_or(signal.exit_rule.start_time);
        return combine_date_time_ms(signal.date, time_str);
    }
    return std::nullopt;
}

std::string to_lower_trim(const std::string& value) {
    size_t start = value.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) return "";
    size_t end = value.find_last_not_of(" \t\n\r");
    std::string trimmed = value.substr(start, end - start + 1);
    std::transform(trimmed.begin(), trimmed.end(), trimmed.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return trimmed;
}

std::string normalize_stoploss_size(const std::string& value) {
    std::string key = to_lower_trim(value);
    static const std::unordered_map<std::string, std::string> aliases = {
        {"large", "big"}, {"med", "medium"}, {"s", "small"}, {"m", "medium"}, {"b", "big"}};
    if (auto it = aliases.find(key); it != aliases.end()) key = it->second;
    if (key != "small" && key != "medium" && key != "big") {
        throw std::invalid_argument("stoploss_size must be small, medium, or big — got '" + value + "'");
    }
    return key;
}

std::optional<double> normalize_explicit_volume(double size, double min_volume, double max_volume,
                                                  double volume_step) {
    if (size <= 0.0) return std::nullopt;
    if (volume_step > 0.0) size = core::execution::round_volume(size, volume_step);
    if (size < min_volume) return std::nullopt;
    if (max_volume > 0.0 && size > max_volume) return std::nullopt;
    return size;
}

double max_lots_no_leverage(double capital, double entry_price, double point_value, double volume_step,
                             double leverage) {
    const double notional_per_lot = entry_price * point_value;
    if (notional_per_lot <= 0.0) return 0.0;
    const double effective_leverage = std::max(1.0, leverage);
    return core::execution::round_volume((kCashCapitalFraction * capital * effective_leverage) / notional_per_lot,
                                          volume_step);
}

// At fixed risk % with no leverage: smallest stop -> largest affordable lots
// (cash cap); widest stop -> smallest lots (broker minimum).
std::optional<std::pair<double, double>> stop_distance_bounds(double capital, double risk_per_trade,
                                                                double point_value, double commission_per_lot_usd,
                                                                double min_volume, double max_lots_cash,
                                                                double volume_max) {
    if (max_lots_cash < min_volume || point_value <= 0.0) return std::nullopt;

    const double risk_amount = capital * risk_per_trade;
    const double comm = std::max(0.0, commission_per_lot_usd);

    const double loss_max = core::execution::risk_per_lot_at_stop(0.0, point_value, comm) * max_lots_cash;
    if (risk_amount <= loss_max && comm > 0.0) return std::nullopt;

    double d_min = (risk_amount - comm * max_lots_cash) / (point_value * max_lots_cash);
    const double d_max = (risk_amount - comm * min_volume) / (point_value * min_volume);

    if (volume_max > 0.0) {
        const double d_min_vol = (risk_amount - comm * volume_max) / (point_value * volume_max);
        d_min = std::max(d_min, d_min_vol);
    }

    if (d_min <= 0.0 || d_min > d_max) return std::nullopt;
    return std::make_pair(d_min, d_max);
}

// Medium uses the geometric mean (better centers a multiplicative range than
// the arithmetic mean would).
double pick_stop_distance(double d_min, double d_max, const std::string& stoploss_size) {
    if (stoploss_size == "small") return d_min;
    if (stoploss_size == "big") return d_max;
    return std::sqrt(d_min * d_max);
}

double lots_for_stop_distance(double stop_distance, double capital, double risk_per_trade, double point_value,
                               double commission_per_lot_usd, double volume_step, double min_volume,
                               double volume_max, double max_lots_cash) {
    const double risk_amount = capital * risk_per_trade;
    const double per_lot = core::execution::risk_per_lot_at_stop(stop_distance, point_value, commission_per_lot_usd);
    if (per_lot <= 0.0) return 0.0;
    const double raw = risk_amount / per_lot;
    const double size = core::execution::normalize_volume(raw, min_volume, volume_max, volume_step);
    return std::min(size, max_lots_cash);
}

struct StopAndSize {
    std::optional<double> stop_price;
    std::optional<double> size;
    std::string reason;  // empty on success
};

StopAndSize resolve_stop_and_size(double entry_price, const std::string& direction, double capital,
                                   double risk_per_trade, const std::string& stoploss_size, const SymbolSpecs& specs,
                                   double commission_per_lot_usd,
                                   const std::optional<core::execution::OrderRule>& stop_rule, double leverage) {
    const double point_value = specs.point_value;
    const double min_volume = specs.volume_min;
    const double volume_step = specs.volume_step;
    const double volume_max = specs.volume_max;

    const double max_lots_cash = max_lots_no_leverage(capital, entry_price, point_value, volume_step, leverage);
    if (max_lots_cash < min_volume) {
        return {std::nullopt, std::nullopt, "Insufficient capital (no leverage)"};
    }

    if (stop_rule.has_value() && stop_rule->type == "fixed_price") {
        const std::optional<double> fixed_price = stop_rule->stop_price.has_value() ? stop_rule->stop_price : stop_rule->price;
        if (!fixed_price.has_value()) {
            return {std::nullopt, std::nullopt, "Fixed stop price not provided"};
        }
        const double stop_price = *fixed_price;
        if (stop_price <= 0.0) {
            return {std::nullopt, std::nullopt, "Invalid fixed stop price"};
        }
        if (direction == "buy" && stop_price >= entry_price) {
            return {std::nullopt, std::nullopt, "Fixed stop price must be below entry for buy"};
        }
        if (direction == "sell" && stop_price <= entry_price) {
            return {std::nullopt, std::nullopt, "Fixed stop price must be above entry for sell"};
        }

        const double stop_distance = std::abs(entry_price - stop_price);
        const auto bounds =
            stop_distance_bounds(capital, risk_per_trade, point_value, commission_per_lot_usd, min_volume,
                                  max_lots_cash, volume_max);
        if (!bounds.has_value()) {
            return {std::nullopt, std::nullopt, "Stop size not affordable"};
        }
        const auto [d_min, d_max] = *bounds;
        if (stop_distance < d_min || stop_distance > d_max) {
            return {std::nullopt, std::nullopt, "Fixed stop price outside affordable risk range"};
        }

        const double size = lots_for_stop_distance(stop_distance, capital, risk_per_trade, point_value,
                                                     commission_per_lot_usd, volume_step, min_volume, volume_max,
                                                     max_lots_cash);
        if (size < min_volume) {
            return {std::nullopt, std::nullopt, "Stop size not affordable"};
        }
        return {stop_price, size, ""};
    }

    const auto bounds = stop_distance_bounds(capital, risk_per_trade, point_value, commission_per_lot_usd,
                                              min_volume, max_lots_cash, volume_max);
    if (!bounds.has_value()) {
        return {std::nullopt, std::nullopt, "Stop size not affordable"};
    }
    const auto [d_min, d_max] = *bounds;
    const double stop_distance = pick_stop_distance(d_min, d_max, stoploss_size);
    const double size = lots_for_stop_distance(stop_distance, capital, risk_per_trade, point_value,
                                                 commission_per_lot_usd, volume_step, min_volume, volume_max,
                                                 max_lots_cash);
    if (size < min_volume) {
        return {std::nullopt, std::nullopt, "Stop size not affordable"};
    }

    const double stop_price = direction == "buy" ? entry_price - stop_distance : entry_price + stop_distance;
    return {stop_price, size, ""};
}

struct FillCosts {
    double commission_usd = 0.0;
    double slippage_usd = 0.0;
    double entry_spread = 0.0;
    double exit_spread = 0.0;
    double entry_spread_cost_usd = 0.0;
    double exit_spread_cost_usd = 0.0;
    double spread_cost_usd = 0.0;
    double gross_pnl = 0.0;
};

FillCosts fill_costs(const std::string& direction, double entry_price, double exit_price, int entry_idx,
                      int exit_idx, double lot_size, double point_value, double commission_per_lot_usd,
                      const TickArrays& ticks) {
    const double raw_entry = direction == "buy" ? ticks.ask[entry_idx] : ticks.bid[entry_idx];
    const double raw_exit = direction == "buy" ? ticks.bid[exit_idx] : ticks.ask[exit_idx];

    FillCosts c;
    c.entry_spread = core::execution::bid_ask_spread(ticks.bid[entry_idx], ticks.ask[entry_idx]);
    c.exit_spread = core::execution::bid_ask_spread(ticks.bid[exit_idx], ticks.ask[exit_idx]);
    c.slippage_usd =
        core::execution::slippage_cost_usd(entry_price, exit_price, raw_entry, raw_exit, lot_size, point_value);
    c.spread_cost_usd = core::execution::spread_cost_usd(c.entry_spread, c.exit_spread, lot_size, point_value);
    c.entry_spread_cost_usd = core::execution::spread_leg_cost_usd(c.entry_spread, lot_size, point_value);
    c.exit_spread_cost_usd = core::execution::spread_leg_cost_usd(c.exit_spread, lot_size, point_value);
    c.gross_pnl = direction == "buy" ? (exit_price - entry_price) * lot_size * point_value
                                      : (entry_price - exit_price) * lot_size * point_value;
    c.commission_usd = core::execution::commission_usd(lot_size, commission_per_lot_usd);
    return c;
}

struct IcebergFill {
    double price;
    double lots;
    int tick_index;
};

FillCosts fill_costs_iceberg(const std::string& direction, const std::vector<IcebergFill>& fills, double exit_price,
                              int exit_idx, double point_value, double commission_per_lot_usd,
                              const TickArrays& ticks) {
    double total_lots = 0.0;
    for (const auto& f : fills) total_lots += f.lots;
    if (total_lots <= 0.0) return {};

    FillCosts c;
    for (const auto& f : fills) {
        const double raw_entry = direction == "buy" ? ticks.ask[f.tick_index] : ticks.bid[f.tick_index];
        const double leg_spread = core::execution::bid_ask_spread(ticks.bid[f.tick_index], ticks.ask[f.tick_index]);
        c.entry_spread = leg_spread;  // last leg's spread, matching Python's entry_spread_ref
        c.entry_spread_cost_usd += core::execution::spread_leg_cost_usd(leg_spread, f.lots, point_value);
        c.slippage_usd += std::abs(f.price - raw_entry) * f.lots * point_value;
        c.gross_pnl += direction == "buy" ? (exit_price - f.price) * f.lots * point_value
                                           : (f.price - exit_price) * f.lots * point_value;
    }

    const double raw_exit = direction == "buy" ? ticks.bid[exit_idx] : ticks.ask[exit_idx];
    c.exit_spread = core::execution::bid_ask_spread(ticks.bid[exit_idx], ticks.ask[exit_idx]);
    c.exit_spread_cost_usd = core::execution::spread_leg_cost_usd(c.exit_spread, total_lots, point_value);
    c.slippage_usd += std::abs(exit_price - raw_exit) * total_lots * point_value;
    c.spread_cost_usd = c.entry_spread_cost_usd + c.exit_spread_cost_usd;
    c.commission_usd = core::execution::commission_usd(total_lots, commission_per_lot_usd);
    return c;
}

struct SequentialFillResult {
    std::vector<IcebergFill> fills;
    double used_margin = 0.0;
    std::string error;  // empty on success
};

SequentialFillResult fill_sequential_entries(const TickArrays& ticks, const TradeSignal& signal,
                                              const SymbolSpecs& specs, const std::vector<double>& chunks,
                                              const ExecutionProfile& profile, std::optional<int64_t> exit_time_ms,
                                              double entry_price, int entry_idx, double leverage, double margin_pool,
                                              bool portfolio_book, const std::vector<bool>* news_blocked,
                                              int ticks_between_fills, double price_impact_per_level_pct) {
    const double min_volume = specs.volume_min;
    std::vector<IcebergFill> fills;
    double used_margin = 0.0;
    leverage = std::max(1.0, leverage);
    const int tick_gap = std::max(1, ticks_between_fills);

    for (size_t i = 0; i < chunks.size(); ++i) {
        const double remaining = margin_pool - used_margin;
        const double ref_price = (i == 0) ? entry_price : (fills.empty() ? entry_price : fills.back().price);
        const auto [chunk_fill, chunk_margin] = core::execution::scale_lots_to_available_margin(
            specs, chunks[i], remaining, leverage, ref_price, portfolio_book);

        if (chunk_fill < min_volume) {
            if (fills.empty()) return {{}, 0.0, "Insufficient margin"};
            break;
        }

        double ep;
        int ei;
        if (i == 0) {
            ep = entry_price;
            ei = entry_idx;
        } else {
            const int start = fills.back().tick_index + tick_gap;
            if (start >= static_cast<int>(ticks.ts_ms.size())) break;
            ei = start;
            if (news_blocked != nullptr && (*news_blocked)[ei]) break;
            if (exit_time_ms.has_value() && ticks.ts_ms[ei] >= *exit_time_ms) break;

            double raw = signal.direction == "buy" ? ticks.ask[ei] : ticks.bid[ei];
            if (price_impact_per_level_pct > 0.0) {
                const double impact = static_cast<double>(i) * price_impact_per_level_pct;
                raw *= (signal.direction == "buy") ? (1.0 + impact) : (1.0 - impact);
            }
            ep = apply_price_slippage(raw, signal.direction, profile, /*is_entry=*/true, signal.date);
        }

        fills.push_back({ep, chunk_fill, ei});
        used_margin += chunk_margin;
    }

    if (fills.empty()) return {{}, 0.0, "Insufficient margin"};
    return {fills, used_margin, ""};
}

// Worst/best open P&L and a kOpenPnlPathPoints-point P&L path between the entry
// tick and the exit tick (inclusive). Marks each tick to the side the position
// would be closed on (bid for a long, ask for a short). The path sample for
// moment k is the last tick at or before t0 + (t1 - t0) * k / (points - 1).
// One pass over the trade's own ticks -- no effect on the simulation itself.
struct TradeSwing {
    double mae_usd = 0.0;
    double mfe_usd = 0.0;
    std::string path;
};

TradeSwing compute_trade_swing(const TickArrays& ticks, bool is_buy, double entry_price, double lots,
                                double point_value, int from_idx, int to_idx) {
    TradeSwing out;
    if (from_idx < 0 || to_idx < from_idx || to_idx >= static_cast<int>(ticks.ts_ms.size())) return out;

    const double scale = lots * point_value;
    auto open_pnl = [&](int i) { return (is_buy ? ticks.bid[i] - entry_price : entry_price - ticks.ask[i]) * scale; };

    const int64_t t0 = ticks.ts_ms[from_idx];
    const int64_t span = ticks.ts_ms[to_idx] - t0;
    constexpr int n = kOpenPnlPathPoints;
    auto target_ms = [&](int k) { return t0 + span * k / (n - 1); };

    std::vector<double> path(n, 0.0);
    double worst = 0.0, best = 0.0;
    double prev = open_pnl(from_idx);
    int k = 0;
    for (int i = from_idx; i <= to_idx; ++i) {
        const double v = open_pnl(i);
        const int64_t ts = ticks.ts_ms[i];
        while (k < n && target_ms(k) < ts) path[k++] = prev;   // last tick strictly before the moment
        while (k < n && target_ms(k) <= ts) path[k++] = v;     // a tick exactly on the moment
        worst = std::min(worst, v);
        best = std::max(best, v);
        prev = v;
    }
    while (k < n) path[k++] = prev;
    // Several ticks can share the exit tick's millisecond; the last point must be the exit tick itself.
    path[n - 1] = prev;

    out.mae_usd = worst;
    out.mfe_usd = best;
    for (int j = 0; j < n; ++j) {
        if (j > 0) out.path += '|';
        out.path += std::format("{:.2f}", path[j]);
    }
    return out;
}

}  // namespace

TradeSimulationResult simulate_trade(const TickArrays& ticks, const TradeSignal& signal, const SymbolSpecs& specs,
                                      double capital, const ExecutionProfile& profile, double commission_per_lot_usd,
                                      double leverage, const std::vector<bool>* news_blocked,
                                      const SimulateTradeSettings& sim_settings, std::optional<double> available_margin,
                                      bool portfolio_book, double lot_size_multiplier) {
    std::vector<IcebergFill> iceberg_entry_fills;
    int iceberg_slices_count = 1;
    std::string iceberg_chunks_str;

    const OrderExecutionSettings& order_settings = sim_settings.order_settings;
    const double point_value = specs.point_value;
    const double commission_per_lot = std::max(0.0, commission_per_lot_usd);

    // Filled in once the entry is resolved; captured by the `result` lambda.
    double entry_price = 0.0;
    double size = 0.0;
    int entry_idx = 0;
    std::optional<int64_t> entry_dt_ms;
    double risk_stop_distance = 0.0;  // set once the stop is known; only used for the trade's risk_usd

    const int n_ticks = static_cast<int>(ticks.ts_ms.size());

    auto make_result = [&](double pnl, const std::string& reason, std::optional<double> ep, double lots,
                            std::optional<int> exit_idx, std::optional<double> exit_price) -> TradeSimulationResult {
        TradeSimulationResult r;
        r.reason = reason;
        r.entry_price = ep;
        r.lot_size = lots;
        r.exit_dt_ms = exit_idx.has_value() ? std::optional<int64_t>(ticks.ts_ms[*exit_idx]) : std::nullopt;
        r.entry_dt_ms = ep.has_value() ? entry_dt_ms : std::nullopt;
        r.iceberg_slices = iceberg_slices_count;
        r.iceberg_chunks = iceberg_chunks_str;
        r.pnl = pnl;

        if (ep.has_value() && exit_price.has_value() && exit_idx.has_value() && lots > 0.0) {
            FillCosts c;
            if (!iceberg_entry_fills.empty()) {
                c = fill_costs_iceberg(signal.direction, iceberg_entry_fills, *exit_price, *exit_idx, point_value,
                                        commission_per_lot, ticks);
                r.pnl = c.gross_pnl - c.commission_usd;
            } else {
                c = fill_costs(signal.direction, *ep, *exit_price, entry_idx, *exit_idx, lots, point_value,
                                commission_per_lot, ticks);
            }
            r.commission_usd = c.commission_usd;
            r.slippage_usd = c.slippage_usd;
            r.entry_spread = c.entry_spread;
            r.exit_spread = c.exit_spread;
            r.entry_spread_cost_usd = c.entry_spread_cost_usd;
            r.exit_spread_cost_usd = c.exit_spread_cost_usd;
            r.spread_cost_usd = c.spread_cost_usd;
            r.gross_pnl = c.gross_pnl;

            const auto swing = compute_trade_swing(ticks, signal.direction == "buy", *ep, lots, point_value,
                                                    entry_idx, *exit_idx);
            r.mae_usd = swing.mae_usd;
            r.mfe_usd = swing.mfe_usd;
            r.open_pnl_path = swing.path;
            r.risk_usd = risk_stop_distance * lots * point_value;
        }
        return r;
    };

    const auto exit_time_ms = apply_exit_rule(signal);
    const auto entry_fill = core::execution::resolve_order_fill(ticks, signal.direction, signal.entry_rule, profile,
                                                                  signal.date, /*is_entry=*/true, &order_settings,
                                                                  exit_time_ms);
    if (!entry_fill.has_value()) {
        return make_result(0.0, exit_time_ms.has_value() ? "Order expired" : "Not filled", std::nullopt, 0.0,
                            std::nullopt, std::nullopt);
    }
    entry_price = entry_fill->price;
    entry_idx = entry_fill->tick_index;
    entry_dt_ms = ticks.ts_ms[entry_idx];
    const int64_t entry_ts_ms = *entry_dt_ms;
    int position_open_idx = entry_idx;

    if (exit_time_ms.has_value() && entry_ts_ms >= *exit_time_ms) {
        return make_result(0.0, "After hard close", std::nullopt, 0.0, std::nullopt, std::nullopt);
    }
    if (news_blocked != nullptr && (*news_blocked)[entry_idx]) {
        return make_result(0.0, "News block", std::nullopt, 0.0, std::nullopt, std::nullopt);
    }

    const double min_volume = specs.volume_min;
    const double volume_step = specs.volume_step;
    const double volume_max = specs.volume_max;

    double stop_price;
    double stop_distance;

    // Path 1: explicit fixed stop distance + fixed lot size.
    if (signal.stoploss_points.has_value() && signal.lot_size.has_value()) {
        stop_distance = *signal.stoploss_points;
        if (stop_distance <= 0.0) {
            return make_result(0.0, "Invalid stoploss distance", std::nullopt, 0.0, std::nullopt, std::nullopt);
        }
        // Lot scaling (account growth) may grow the lots, but never past what the broker allows: the symbol's
        // volume_max is a hard ceiling, so scaled lots stop growing and sit AT the cap (the trade is still
        // taken). Without this the scaled size exceeded volume_max and the whole trade was rejected as "outside
        // volume bounds". A BASE lot_size that is itself above the cap is still a config error and still rejected.
        double requested_lots = *signal.lot_size * lot_size_multiplier;
        if (lot_size_multiplier > 1.0 && volume_max > 0.0 && *signal.lot_size <= volume_max && requested_lots > volume_max) {
            requested_lots = volume_max;
        }
        const auto normalized = normalize_explicit_volume(requested_lots, min_volume, volume_max, volume_step);
        if (!normalized.has_value()) {
            return make_result(0.0, "Lot size outside symbol volume bounds", std::nullopt, 0.0, std::nullopt,
                                std::nullopt);
        }
        size = *normalized;
        stop_price = signal.direction == "buy" ? entry_price - stop_distance : entry_price + stop_distance;
    }
    // Path 2: risk-based sizing via risk_per_trade + stoploss_size.
    else if (signal.risk_per_trade > 0.0 && signal.stoploss_size.has_value()) {
        std::string stoploss_size_norm;
        try {
            stoploss_size_norm = normalize_stoploss_size(*signal.stoploss_size);
        } catch (const std::invalid_argument& exc) {
            return make_result(0.0, exc.what(), entry_price, 0.0, std::nullopt, std::nullopt);
        }
        const auto resolved = resolve_stop_and_size(entry_price, signal.direction, capital, signal.risk_per_trade,
                                                      stoploss_size_norm, specs, commission_per_lot_usd,
                                                      signal.stop_rule, leverage);
        if (!resolved.stop_price.has_value()) {
            return make_result(0.0, resolved.reason, entry_price, 0.0, std::nullopt, std::nullopt);
        }
        stop_price = *resolved.stop_price;
        size = *resolved.size;
        stop_distance = std::abs(entry_price - stop_price);
    } else {
        return make_result(0.0, "Missing stoploss or lot size", std::nullopt, 0.0, std::nullopt, std::nullopt);
    }
    risk_stop_distance = stop_distance;

    leverage = std::max(1.0, leverage);
    const double margin_pool = available_margin.value_or(capital);

    const auto& iceberg_settings = sim_settings.iceberg_settings;
    const auto& depth_settings = sim_settings.depth_settings;
    int ticks_between_fills = 1;
    double price_impact_per_level_pct = 0.0;
    std::string partial_fill_mode;
    std::vector<double> planned_chunks;

    if (iceberg_settings.enabled) {
        planned_chunks = core::execution::split_lots_for_iceberg(size, iceberg_settings.num_orders, min_volume,
                                                                    volume_max, volume_step, true);
        partial_fill_mode = "iceberg";
        ticks_between_fills = std::max(1, iceberg_settings.tick_delay);
    } else if (depth_settings.enabled()) {
        planned_chunks = core::execution::plan_depth_fills(size, depth_settings, min_volume, volume_max, volume_step);
        ticks_between_fills = core::execution::kTicksPerSlice;
        price_impact_per_level_pct = core::execution::kPriceImpactPerLevelPct;
        partial_fill_mode = "large_lot";
    } else {
        planned_chunks = {size};
    }

    double used_margin;

    if (planned_chunks.size() > 1) {
        auto seq = fill_sequential_entries(ticks, signal, specs, planned_chunks, profile, exit_time_ms, entry_price,
                                            entry_idx, leverage, margin_pool, portfolio_book, news_blocked,
                                            ticks_between_fills, price_impact_per_level_pct);
        if (!seq.error.empty() || seq.fills.empty()) {
            const std::string reason = !seq.error.empty() ? seq.error
                                        : (partial_fill_mode == "large_lot" ? "Large lot not filled"
                                                                             : "Iceberg not filled");
            return make_result(0.0, reason, entry_price, 0.0, std::nullopt, std::nullopt);
        }
        iceberg_entry_fills = seq.fills;
        iceberg_slices_count = static_cast<int>(seq.fills.size());
        {
            std::string chunks_str;
            for (size_t i = 0; i < seq.fills.size(); ++i) {
                if (i > 0) chunks_str += "|";
                chunks_str += std::format("{}", seq.fills[i].lots);
            }
            iceberg_chunks_str = chunks_str;
        }
        size = 0.0;
        for (const auto& f : seq.fills) size += f.lots;
        double weighted_price = 0.0;
        for (const auto& f : seq.fills) weighted_price += f.price * f.lots;
        entry_price = weighted_price / size;
        entry_idx = seq.fills.front().tick_index;
        position_open_idx = seq.fills.back().tick_index;
        entry_dt_ms = ticks.ts_ms[entry_idx];
        used_margin = core::execution::margin_for_position(specs, size, entry_price, leverage, portfolio_book);
        stop_price = signal.direction == "buy" ? entry_price - stop_distance : entry_price + stop_distance;
    } else {
        const auto [filled, margin_used] =
            core::execution::scale_lots_to_available_margin(specs, size, margin_pool, leverage, entry_price, portfolio_book);
        if (filled < min_volume) {
            return make_result(0.0, "Insufficient margin", entry_price, 0.0, std::nullopt, std::nullopt);
        }
        size = filled;
        used_margin = margin_used;
    }

    const double initial_stop_price = stop_price;
    std::optional<double> trail_offset;
    if (signal.trailing_stop_multiplier.has_value() && *signal.trailing_stop_multiplier > 0.0) {
        trail_offset = stop_distance * (*signal.trailing_stop_multiplier);
    }

    const bool breakeven_enabled = signal.breakeven_multiplier.has_value() && *signal.breakeven_multiplier > 0.0;
    double breakeven_price = 0.0;
    std::optional<double> breakeven_trigger;
    if (breakeven_enabled) {
        breakeven_price = entry_price;
        breakeven_trigger = signal.direction == "buy" ? entry_price + stop_distance * (*signal.breakeven_multiplier)
                                                        : entry_price - stop_distance * (*signal.breakeven_multiplier);
    }

    std::optional<double> take_profit_price;
    if (signal.take_profit_multiplier.has_value()) {
        take_profit_price = signal.direction == "buy"
                                 ? entry_price + stop_distance * (*signal.take_profit_multiplier)
                                 : entry_price - stop_distance * (*signal.take_profit_multiplier);
    }

    const double margin_stop_pct = sim_settings.margin_stop_pct;
    bool breakeven_activated = false;
    double best_favorable = entry_price;
    std::set<std::string> consumed_file_exits;

    auto pnl_long = [&](double exit_price) {
        const double gross = (exit_price - entry_price) * size * point_value;
        return core::execution::net_pnl_after_commission(gross, size, commission_per_lot);
    };
    auto pnl_short = [&](double exit_price) {
        const double gross = (entry_price - exit_price) * size * point_value;
        return core::execution::net_pnl_after_commission(gross, size, commission_per_lot);
    };
    auto pnl_for = [&](double exit_price) { return signal.direction == "buy" ? pnl_long(exit_price) : pnl_short(exit_price); };

    auto exit_fill_price = [&](int trigger_idx, bool use_bid) -> std::optional<FillResult> {
        int delay = sample_exit_delay_ticks(profile, signal.date, signal.direction);
        delay = std::max(delay, order_settings.stop_fill_min_delay_ticks);
        const auto fill_idx = shift_index_with_delay(trigger_idx, delay, n_ticks);
        if (!fill_idx.has_value()) return std::nullopt;
        const double raw = use_bid ? ticks.bid[*fill_idx] : ticks.ask[*fill_idx];
        const double price = apply_price_slippage(raw, signal.direction, profile, /*is_entry=*/false, signal.date);
        return FillResult{price, *fill_idx};
    };

    auto tick_time_str = [&](int tick_idx) -> std::string {
        const int64_t ms_of_day = ((ticks.ts_ms[tick_idx] % 86400000) + 86400000) % 86400000;
        const int hh = static_cast<int>(ms_of_day / 3600000);
        const int mm = static_cast<int>((ms_of_day / 60000) % 60);
        const int ss = static_cast<int>((ms_of_day / 1000) % 60);
        return std::format("{:02d}:{:02d}:{:02d}", hh, mm, ss);
    };

    auto fill_protective_exit = [&](int trigger_idx, double exit_stop_price) -> std::optional<FillResult> {
        const std::string close_dir = core::execution::close_direction(signal.direction);
        const auto rule = core::execution::build_protective_exit_rule(order_settings, exit_stop_price,
                                                                        tick_time_str(trigger_idx), close_dir);
        if (!rule.has_value()) return std::nullopt;
        return core::execution::resolve_order_fill(ticks, close_dir, *rule, profile, signal.date,
                                                     /*is_entry=*/false, &order_settings, exit_time_ms);
    };

    // Ratchets the stop in steps of trail_offset, using only profit beyond
    // the breakeven trigger once breakeven is active (if enabled); if
    // breakeven is off but trailing is on, steps are measured from the
    // initial stop.
    auto apply_stepped_trail = [&](double current_stop) -> double {
        if (!trail_offset.has_value()) return current_stop;
        if (breakeven_enabled && !breakeven_activated) return current_stop;

        if (signal.direction == "buy") {
            const double profit_dist = best_favorable - entry_price;
            double trail_stop;
            if (breakeven_enabled) {
                const double extra_profit = profit_dist - stop_distance * (*signal.breakeven_multiplier);
                if (extra_profit < 0.0) return current_stop;
                const int steps = static_cast<int>(std::floor(extra_profit / (*trail_offset)));
                if (steps < 1) return current_stop;
                trail_stop = entry_price + steps * (*trail_offset);
            } else {
                const int steps = static_cast<int>(std::floor(profit_dist / (*trail_offset)));
                if (steps < 1) return current_stop;
                trail_stop = initial_stop_price + steps * (*trail_offset);
            }
            return std::max(current_stop, trail_stop);
        }

        const double profit_dist = entry_price - best_favorable;
        double trail_stop;
        if (breakeven_enabled) {
            const double extra_profit = profit_dist - stop_distance * (*signal.breakeven_multiplier);
            if (extra_profit < 0.0) return current_stop;
            const int steps = static_cast<int>(std::floor(extra_profit / (*trail_offset)));
            if (steps < 1) return current_stop;
            trail_stop = entry_price - steps * (*trail_offset);
        } else {
            const int steps = static_cast<int>(std::floor(profit_dist / (*trail_offset)));
            if (steps < 1) return current_stop;
            trail_stop = initial_stop_price - steps * (*trail_offset);
        }
        return std::min(current_stop, trail_stop);
    };

    for (int idx = position_open_idx; idx < n_ticks; ++idx) {
        const double ask = ticks.ask[idx];
        const double bid = ticks.bid[idx];

        if (used_margin > 0.0) {
            const double unrealised =
                signal.direction == "buy" ? (bid - entry_price) * size * point_value : (entry_price - ask) * size * point_value;
            const double equity = capital + unrealised;
            if ((equity / used_margin) * 100.0 < margin_stop_pct) {
                const auto ef = exit_fill_price(idx, signal.direction == "buy");
                if (!ef.has_value()) return make_result(0.0, "No ticks after entry", entry_price, size, std::nullopt, std::nullopt);
                return make_result(pnl_for(ef->price), "Margin call", entry_price, size, ef->tick_index, ef->price);
            }
        }

        if (news_blocked != nullptr && (*news_blocked)[idx]) {
            const double min_hold_h = sim_settings.news_min_hours_held_before_exit;
            const double held_h = static_cast<double>(ticks.ts_ms[idx] - entry_ts_ms) / 3.6e6;
            if (min_hold_h <= 0.0 || held_h < min_hold_h) {
                const auto ef = exit_fill_price(idx, signal.direction == "buy");
                if (!ef.has_value()) return make_result(0.0, "No ticks after entry", entry_price, size, std::nullopt, std::nullopt);
                return make_result(pnl_for(ef->price), "News exit", entry_price, size, ef->tick_index, ef->price);
            }
        }

        if (signal.direction == "buy") {
            best_favorable = std::max(best_favorable, bid);
        } else {
            best_favorable = std::min(best_favorable, ask);
        }

        // 1) Breakeven first — move stop to entry once profit reaches breakeven_multiplier x stop.
        if (breakeven_trigger.has_value() && !breakeven_activated) {
            const bool triggered = (signal.direction == "buy" && bid >= *breakeven_trigger) ||
                                    (signal.direction == "sell" && ask <= *breakeven_trigger);
            if (triggered) {
                stop_price = signal.direction == "buy" ? std::max(stop_price, breakeven_price)
                                                         : std::min(stop_price, breakeven_price);
                breakeven_activated = true;
            }
        }

        // 2) Stepped trail only after breakeven (when breakeven is enabled).
        stop_price = apply_stepped_trail(stop_price);

        if (take_profit_price.has_value()) {
            const bool hit = (signal.direction == "buy" && bid >= *take_profit_price) ||
                              (signal.direction == "sell" && ask <= *take_profit_price);
            if (hit) {
                const auto ef = exit_fill_price(idx, signal.direction == "buy");
                if (!ef.has_value()) return make_result(0.0, "No ticks after entry", entry_price, size, std::nullopt, std::nullopt);
                return make_result(pnl_for(ef->price), "Take profit", entry_price, size, ef->tick_index, ef->price);
            }
        }

        const auto file_exit = core::strategy::find_signal_file_exit_idx(signal, entry_idx, idx, ticks.ts_ms,
                                                                            ticks.bid, ticks.ask, consumed_file_exits);
        if (file_exit.has_value()) {
            const auto ef = fill_protective_exit(file_exit->tick_index, file_exit->stop_price);
            if (!ef.has_value()) return make_result(0.0, "No ticks after entry", entry_price, size, std::nullopt, std::nullopt);
            return make_result(pnl_for(ef->price), core::strategy::kSignalExitReason, entry_price, size,
                                ef->tick_index, ef->price);
        }

        const bool stop_hit =
            (signal.direction == "buy" && bid <= stop_price) || (signal.direction == "sell" && ask >= stop_price);
        if (stop_hit) {
            const auto ef = fill_protective_exit(idx, stop_price);
            if (!ef.has_value()) return make_result(0.0, "No ticks after entry", entry_price, size, std::nullopt, std::nullopt);

            constexpr double eps = 1e-12;
            const bool trailed_above_be =
                trail_offset.has_value() && breakeven_activated &&
                ((signal.direction == "buy" && stop_price > entry_price + eps) ||
                 (signal.direction == "sell" && stop_price < entry_price - eps));
            const bool trailed_from_initial =
                trail_offset.has_value() && !breakeven_enabled &&
                ((signal.direction == "buy" && stop_price > initial_stop_price + eps) ||
                 (signal.direction == "sell" && stop_price < initial_stop_price - eps));

            std::string reason;
            if (trailed_above_be || trailed_from_initial) {
                reason = "Trailing stop";
            } else if (breakeven_activated) {
                reason = "Breakeven";
            } else {
                reason = "Stop loss";
            }
            return make_result(pnl_for(ef->price), reason, entry_price, size, ef->tick_index, ef->price);
        }

        if (exit_time_ms.has_value() && ticks.ts_ms[idx] >= *exit_time_ms) {
            const auto ef = exit_fill_price(idx, signal.direction == "buy");
            if (!ef.has_value()) return make_result(0.0, "No ticks after entry", entry_price, size, std::nullopt, std::nullopt);
            return make_result(pnl_for(ef->price), kDailyHardCloseReason, entry_price, size, ef->tick_index, ef->price);
        }
    }

    return make_result(0.0, "No exit signal", entry_price, size, std::nullopt, std::nullopt);
}

}  // namespace core::simulation
