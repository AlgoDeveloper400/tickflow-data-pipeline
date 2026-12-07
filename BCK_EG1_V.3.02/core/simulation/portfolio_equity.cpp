#include "core/simulation/portfolio_equity.h"

#include <algorithm>
#include <chrono>

#include "core/execution/commission.h"

namespace core::simulation {

double position_unrealized(const std::string& direction, double entry_price, std::optional<double> bid,
                            std::optional<double> ask, double lots, double point_value) {
    if (!bid.has_value() || !ask.has_value()) {
        return 0.0;
    }
    if (direction == "buy") {
        return (*bid - entry_price) * lots * point_value;
    }
    return (entry_price - *ask) * lots * point_value;
}

double position_close_pnl(const std::string& direction, double entry_price, double exit_price, double lots,
                           double point_value, double commission_per_lot_usd) {
    const double gross =
        direction == "buy" ? (exit_price - entry_price) * lots * point_value : (entry_price - exit_price) * lots * point_value;
    return core::execution::net_pnl_after_commission(gross, lots, commission_per_lot_usd);
}

namespace {

double exit_fill(const std::string& direction, double bid, double ask) { return direction == "buy" ? bid : ask; }

}  // namespace

std::pair<std::optional<double>, std::optional<double>> quote_at(
    const std::string& symbol, int64_t ts_ms, const std::unordered_map<std::string, TickBounds>& tick_bounds) {
    using namespace std::chrono;

    const auto day = year_month_day{floor<days>(sys_time<milliseconds>{milliseconds{ts_ms}})};
    TickBounds bounds;
    if (const auto it = tick_bounds.find(symbol); it != tick_bounds.end()) {
        bounds = it->second;
    }

    const auto ticks = core::data::get_day_ticks(symbol, day, bounds.start, bounds.end);
    if (ticks.empty()) {
        return {std::nullopt, std::nullopt};
    }

    // np.searchsorted(arr, t_ns, side="right") - 1: index of the last tick at or before ts_ms.
    std::vector<int64_t> ts_only;
    ts_only.reserve(ticks.size());
    for (const auto& t : ticks) ts_only.push_back(t.ts_ms);
    const auto it = std::upper_bound(ts_only.begin(), ts_only.end(), ts_ms);
    const auto pos = (it - ts_only.begin()) - 1;
    if (pos < 0) {
        return {std::nullopt, std::nullopt};
    }
    return {ticks[static_cast<size_t>(pos)].bid, ticks[static_cast<size_t>(pos)].ask};
}

double book_equity(double cash, const std::unordered_map<int, OpenPosition>& open_positions,
                    const std::unordered_map<std::string, core::data::SymbolSpecs>& specs_by_symbol, int64_t ts_ms,
                    const std::unordered_map<std::string, TickBounds>& tick_bounds) {
    double equity = cash;
    for (const auto& [id, pos] : open_positions) {
        const auto& specs = specs_by_symbol.at(pos.symbol);
        const auto [bid, ask] = quote_at(pos.symbol, ts_ms, tick_bounds);
        equity += position_unrealized(pos.direction, pos.entry_price, bid, ask, pos.filled_lots, specs.point_value);
    }
    return equity;
}

void monitor_open_positions(
    double cash, std::unordered_map<int, OpenPosition>& open_positions,
    const std::unordered_map<std::string, core::data::SymbolSpecs>& specs_by_symbol, int64_t to_ts_ms,
    const std::unordered_map<std::string, TickBounds>& tick_bounds, double margin_stop_pct,
    double commission_per_lot_usd,
    const std::function<bool(const OpenPosition&, int64_t ts_ms, double pnl, const std::string& reason)>&
        close_trade_fn) {
    double total_margin = 0.0;
    for (const auto& [id, pos] : open_positions) total_margin += pos.margin_used;
    if (total_margin <= 0.0) {
        return;
    }

    const int64_t ts = to_ts_ms;
    double unrealized_total = 0.0;
    for (const auto& [id, pos] : open_positions) {
        const auto& specs = specs_by_symbol.at(pos.symbol);
        const auto [bid, ask] = quote_at(pos.symbol, ts, tick_bounds);
        unrealized_total += position_unrealized(pos.direction, pos.entry_price, bid, ask, pos.filled_lots, specs.point_value);
    }
    const double equity = cash + unrealized_total;
    if ((equity / total_margin) * 100.0 >= margin_stop_pct) {
        return;
    }

    std::vector<std::pair<int, OpenPosition>> to_close(open_positions.begin(), open_positions.end());
    open_positions.clear();
    for (auto& [id, pos] : to_close) {
        const auto& specs = specs_by_symbol.at(pos.symbol);
        const auto [bid, ask] = quote_at(pos.symbol, ts, tick_bounds);
        double raw_pnl;
        if (!bid.has_value() || !ask.has_value()) {
            raw_pnl = pos.pnl;
        } else {
            const double exit_px = exit_fill(pos.direction, *bid, *ask);
            raw_pnl = position_close_pnl(pos.direction, pos.entry_price, exit_px, pos.filled_lots, specs.point_value,
                                          commission_per_lot_usd);
        }
        close_trade_fn(pos, ts, raw_pnl, "Portfolio margin call");
    }
}

}  // namespace core::simulation
