#include "core/simulation/engine.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>

#include "core/config/config_loader.h"
#include "core/data/data_loader.h"
#include "core/execution/iceberg_orders.h"
#include "core/execution/lot_scaling.h"
#include "core/execution/market_depth.h"
#include "core/execution/order_fills.h"
#include "core/execution/order_settings.h"
#include "core/platform/money_format.h"
#include "core/strategy/active_strategy.h"

namespace core::simulation {

namespace {

using core::strategy::get_signal_years;
using core::strategy::load_signals;
using core::strategy::max_trades_per_day;
using core::strategy::max_trades_per_week;
using core::strategy::random_daily_signal_settings;
using core::strategy::symbol_trading_cfg;

// Accepts either a fraction (0.30) or a percent (30.0) — matches Python's
// _normalize_drawdown_stop exactly, including the "1.0 = disabled" meaning.
double normalize_drawdown_stop(double value) {
    if (value > 1.0) value /= 100.0;
    return value;
}

// "YYYY-MM-DD", built manually for the same reason signal_provider.cpp does
// (independent of chrono-formatting library support) — used only for verbose
// console logging here.
std::string to_date_string(std::chrono::year_month_day date) {
    std::ostringstream out;
    out << std::setfill('0') << std::setw(4) << static_cast<int>(date.year()) << '-' << std::setw(2)
        << static_cast<unsigned>(date.month()) << '-' << std::setw(2) << static_cast<unsigned>(date.day());
    return out.str();
}

// date -> that day's actionable signals, sorted by entry_rule.start_time —
// matches Python's _collect_signals_by_date (loads year by year, re-filters
// each batch to the requested year/date window, sorts each day's list).
std::map<std::chrono::year_month_day, std::vector<core::strategy::TradeSignal>> collect_signals_by_date(
    const std::string& symbol, const std::vector<int>& years,
    std::optional<std::chrono::year_month_day> tick_start_date,
    std::optional<std::chrono::year_month_day> tick_end_date) {
    std::map<std::chrono::year_month_day, std::vector<core::strategy::TradeSignal>> by_date;
    for (int year : years) {
        for (auto& sig : load_signals(symbol, year, tick_start_date, tick_end_date)) {
            if (static_cast<int>(sig.date.year()) != year) continue;
            if (tick_start_date.has_value() && sig.date < *tick_start_date) continue;
            if (tick_end_date.has_value() && sig.date > *tick_end_date) continue;
            by_date[sig.date].push_back(std::move(sig));
        }
    }
    for (auto& [date, list] : by_date) {
        std::stable_sort(list.begin(), list.end(), [](const core::strategy::TradeSignal& a,
                                                        const core::strategy::TradeSignal& b) {
            return a.entry_rule.start_time < b.entry_rule.start_time;
        });
    }
    return by_date;
}

}  // namespace

BacktestResult run_backtest(const std::string& symbol, const BacktestOptions& options) {
    using namespace std::chrono;

    const auto& cfg = core::config::get_trading_params();

    const double initial_capital = options.initial_capital.value_or(cfg.value("initial_capital", 10000.0));
    const double max_drawdown_stop =
        normalize_drawdown_stop(options.max_drawdown_stop.value_or(cfg.value("max_drawdown_stop", 1.0)));
    const core::execution::ExecutionProfile execution_profile =
        options.execution_profile.value_or(core::execution::resolve_execution_profile(cfg));
    const double commission_per_lot_usd =
        options.commission_per_lot_usd.value_or(core::config::get_commission_per_lot_usd());
    const double leverage = cfg.value("leverage", 1.0);

    if (options.verbose) {
        std::cout << "Checking signals for " << symbol << "...\n";
        std::cout << "Execution quality: " << execution_profile.name << "\n";
        const auto& startup_strat_cfg = symbol_trading_cfg(symbol);
        std::cout << "Order execution: " << core::execution::get_order_settings(cfg, &startup_strat_cfg).summary()
                   << "\n";
    }

    std::vector<int> years = options.years.value_or(get_signal_years(symbol));
    std::sort(years.begin(), years.end());

    BacktestResult result;
    if (years.empty()) {
        if (options.verbose) std::cout << "No signals found for " << symbol << "\n";
        return result;
    }

    double capital = initial_capital;
    double peak_capital = capital;
    const auto lot_scaling_settings = core::execution::get_lot_scaling_settings(core::config::get_lot_scaling_params());
    const auto& specs = core::data::load_symbol_specs(symbol);

    core::news::NewsFilter* news_filter = options.news_filter;
    if (news_filter == nullptr) {
        news_filter = core::news::get_shared_news_filter();
        if (options.verbose && news_filter != nullptr) {
            const auto currencies = news_filter->currencies_for_symbol(symbol);
            std::cout << "News filter ON for " << symbol << " (currencies: ";
            if (currencies.empty()) {
                std::cout << "none";
            } else {
                for (size_t i = 0; i < currencies.size(); ++i) {
                    if (i) std::cout << ", ";
                    std::cout << currencies[i];
                }
            }
            std::cout << ")\n";
        }
    }

    core::news::HolidayFilter* holiday_filter = core::news::get_shared_holiday_filter();
    if (options.verbose && holiday_filter != nullptr) {
        std::cout << "Holiday filter ON for " << symbol << " ("
                   << holiday_filter->holiday_dates_for_symbol(symbol).size() << " calendar dates)\n";
    }

    auto signals_by_date = collect_signals_by_date(symbol, years, options.tick_start_date, options.tick_end_date);

    if (options.stoploss_points_override.has_value() || options.lot_size_override.has_value() ||
        options.breakeven_multiplier_override.has_value() || options.trailing_stop_multiplier_override.has_value()) {
        for (auto& [date, day_signals] : signals_by_date) {
            for (auto& sig : day_signals) {
                if (options.stoploss_points_override.has_value()) sig.stoploss_points = *options.stoploss_points_override;
                if (options.lot_size_override.has_value()) sig.lot_size = *options.lot_size_override;
                if (options.breakeven_multiplier_override.has_value()) {
                    sig.breakeven_multiplier = *options.breakeven_multiplier_override > 0.0
                                                    ? std::optional<double>(*options.breakeven_multiplier_override)
                                                    : std::nullopt;
                }
                if (options.trailing_stop_multiplier_override.has_value()) {
                    sig.trailing_stop_multiplier =
                        *options.trailing_stop_multiplier_override > 0.0
                            ? std::optional<double>(*options.trailing_stop_multiplier_override)
                            : std::nullopt;
                }
            }
        }
    }

    if (options.verbose) {
        std::cout << "Starting backtest for " << symbol << ". Years:";
        for (int y : years) std::cout << " " << y;
        std::cout << "\n\n";
    }

    IntradaySessionSettings session_settings;
    {
        const auto& strat_cfg = symbol_trading_cfg(symbol);
        session_settings.sim_settings.order_settings = core::execution::get_order_settings(cfg, &strat_cfg);
        session_settings.sim_settings.iceberg_settings = core::execution::get_iceberg_settings(cfg, core::config::get_iceberg_params(), &strat_cfg);
        session_settings.sim_settings.depth_settings =
            core::execution::get_market_depth_settings(core::config::get_iceberg_params(), &strat_cfg);
        session_settings.sim_settings.news_min_hours_held_before_exit =
            core::config::get_news_min_hours_held_before_exit();
        session_settings.max_signals_per_day = max_trades_per_day(symbol);
        session_settings.max_signals_per_week = max_trades_per_week(symbol);
        const auto [randomize, seed] = random_daily_signal_settings(symbol);
        session_settings.randomize_daily_signals = randomize;
        session_settings.random_seed = seed;
    }

    core::strategy::WeeklyTradeBudget weekly_budget;
    int trade_counter = 0;
    bool stopped_early = false;
    std::string stop_reason;

    for (int year : years) {
        if (stopped_early) break;

        std::vector<year_month_day> year_signal_dates;
        for (const auto& entry : signals_by_date) {
            if (static_cast<int>(entry.first.year()) == year) year_signal_dates.push_back(entry.first);
        }
        if (year_signal_dates.empty()) {
            if (options.verbose) std::cout << "  No signals for " << year << ", skipping.\n";
            continue;
        }

        const std::optional<year_month_day> year_start =
            (options.tick_start_date.has_value() && static_cast<int>(options.tick_start_date->year()) == year)
                ? options.tick_start_date
                : std::nullopt;
        const std::optional<year_month_day> year_end =
            (options.tick_end_date.has_value() && static_cast<int>(options.tick_end_date->year()) == year)
                ? options.tick_end_date
                : std::nullopt;

        if (options.verbose) {
            std::cout << "  " << year << ": simulating " << year_signal_dates.size()
                       << " signal days (weekly tick files load on demand)...\n";
        }

        // Warm every week file this year touches up front, in parallel. Without
        // this the day loop below faults them in one at a time, serialising all
        // of the parquet decoding on a single thread.
        core::data::prefetch_ticks_for_dates(symbol, year_signal_dates, year_start, year_end, /*parallel=*/true);

        int year_days_with_ticks = 0;
        for (const auto& trade_date : year_signal_dates) {
            if (stopped_early) break;

            if (holiday_filter != nullptr && holiday_filter->is_holiday(trade_date, symbol)) continue;

            const auto raw_ticks = core::data::get_day_ticks(symbol, trade_date, year_start, year_end);
            if (raw_ticks.empty()) continue;
            ++year_days_with_ticks;
            const auto day_ticks = core::execution::to_tick_arrays(raw_ticks);

            std::optional<std::vector<bool>> news_blocked;
            if (news_filter != nullptr) {
                news_blocked = news_filter->mask_blocked(day_ticks.ts_ms, symbol);
            }

            // Resolved from capital/peak_capital as of the START of today (not
            // updated again until after today's fills below) -- see
            // core/execution/lot_scaling.h.
            const double lot_size_multiplier =
                core::execution::lot_scaling_multiplier(lot_scaling_settings, initial_capital, peak_capital, capital);

            const auto& candidates = signals_by_date.at(trade_date);
            auto [day_trades, capital_after_day] =
                run_intraday_trades(trade_date, day_ticks, candidates, symbol, specs, capital, execution_profile,
                                     commission_per_lot_usd, leverage, session_settings, news_filter,
                                     news_blocked.has_value() ? &*news_blocked : nullptr, &weekly_budget,
                                     holiday_filter, lot_size_multiplier);
            capital = capital_after_day;
            if (day_trades.empty()) continue;

            for (auto& fill : day_trades) {
                ++trade_counter;
                capital = fill.capital_after;
                peak_capital = std::max(peak_capital, capital);

                if (options.verbose) {
                    std::cout << "Trade " << trade_counter << ": " << to_date_string(trade_date) << " "
                               << fill.signal.direction << " | PnL: " << core::platform::money(fill.pnl) << " | Capital: " << core::platform::money(capital)
                               << " | " << fill.reason << "\n";
                }

                Trade trade;
                trade.date = trade_date;
                trade.max_trades_per_week = max_trades_per_week(symbol);
                trade.fill = std::move(fill);
                result.trades.push_back(std::move(trade));

                if (capital <= 0.0) {
                    capital = 0.0;
                    result.trades.back().fill.capital_after = 0.0;
                    stopped_early = true;
                    stop_reason = "Account blown (capital <= 0)";
                    if (options.verbose) std::cout << "\n  BACKTEST HALTED -- " << stop_reason << "\n";
                    break;
                }

                if (max_drawdown_stop < 1.0) {
                    const double current_drawdown = (peak_capital - capital) / peak_capital;
                    if (current_drawdown >= max_drawdown_stop) {
                        stopped_early = true;
                        // Matches Python's f"...{current_drawdown:.1%} >= {max_drawdown_stop:.1%})"
                        // (percentage, rounded to 1 decimal place).
                        std::ostringstream reason;
                        reason << "Max drawdown reached (" << std::fixed << std::setprecision(1)
                               << (current_drawdown * 100.0) << "% >= " << (max_drawdown_stop * 100.0) << "%)";
                        stop_reason = reason.str();
                        if (options.verbose) std::cout << "\n  BACKTEST HALTED -- " << stop_reason << "\n";
                        break;
                    }
                }
            }
        }

        if (options.verbose && !stopped_early) {
            if (year_days_with_ticks == 0) {
                std::cout << "  " << year << ": no tick data for signal days.\n\n";
            } else {
                std::cout << "  Finished " << year << " (" << year_days_with_ticks << " days with ticks).\n\n";
            }
        }
    }

    if (result.trades.empty()) {
        if (options.verbose) std::cout << "No trades executed (no fills).\n";
        return result;
    }

    std::vector<double> pnl;
    std::vector<year_month_day> trade_dates;
    pnl.reserve(result.trades.size());
    trade_dates.reserve(result.trades.size());
    for (const auto& t : result.trades) {
        pnl.push_back(t.fill.pnl);
        trade_dates.push_back(t.date);
    }

    const int total_trades = static_cast<int>(pnl.size());
    const double win_rate_value = core::metrics::win_rate(pnl);
    const double net_pnl = std::accumulate(pnl.begin(), pnl.end(), 0.0);

    if (options.verbose) {
        std::cout << "\n--- Final Results for " << symbol << " ---\n";
        if (stopped_early) std::cout << "  Stopped early: " << stop_reason << "\n";
        std::cout << "\nTotal filled trades : " << total_trades << "\n";
        std::cout << "Win rate            : " << (win_rate_value * 100.0) << "%\n";
        std::cout << "Net PnL             : " << core::platform::money(net_pnl) << "\n";
        std::cout << "Final capital       : " << core::platform::money(capital) << "\n";
    }

    result.metrics.core = core::metrics::compute_all_metrics(pnl, capital, initial_capital, trade_dates);
    result.metrics.total_trades = total_trades;
    result.metrics.win_rate = win_rate_value;
    result.metrics.final_capital = capital;
    result.metrics.stopped_early = stopped_early;
    result.metrics.stop_reason = stopped_early ? stop_reason : "";

    return result;
}

PortfolioBacktestResult run_portfolio_backtest(const std::vector<PortfolioSymbolJob>& symbol_jobs,
                                                const PortfolioBacktestOptions& options) {
    using namespace std::chrono;

    const auto& cfg = core::config::get_trading_params();
    const double initial_capital = options.initial_capital.value_or(cfg.value("initial_capital", 10000.0));
    const double max_drawdown_stop =
        normalize_drawdown_stop(options.max_drawdown_stop.value_or(cfg.value("max_drawdown_stop", 1.0)));
    const core::execution::ExecutionProfile execution_profile = core::execution::resolve_execution_profile(cfg);
    const double commission_per_lot_usd = core::config::get_commission_per_lot_usd();
    const double leverage = cfg.value("leverage", 1.0);
    const auto max_total_signals_per_day = core::config::get_max_total_signals_per_day();
    const bool use_priority = core::config::get_use_priority();

    core::news::NewsFilter* shared_news = core::news::get_shared_news_filter();
    if (shared_news != nullptr && !symbol_jobs.empty()) {
        for (const auto& cur : shared_news->currencies_for_symbol(symbol_jobs.front().symbol)) {
            shared_news->warm_currency_intervals(cur);
        }
    }
    core::news::HolidayFilter* shared_holiday = core::news::get_shared_holiday_filter();

    std::vector<std::string> symbols;
    symbols.reserve(symbol_jobs.size());
    for (const auto& job : symbol_jobs) symbols.push_back(job.symbol);

    if (options.verbose) {
        std::cout << "\nPortfolio backtest -- ONE account (" << core::platform::money(initial_capital) << ") on:";
        for (size_t i = 0; i < symbols.size(); ++i) std::cout << (i ? ", " : " ") << symbols[i];
        std::cout << "\nExecution quality: " << execution_profile.name << "\n";
    }

    struct SymbolBook {
        int priority = 0;
        core::data::SymbolSpecs specs;
        std::map<year_month_day, std::vector<core::strategy::TradeSignal>> signals_by_date;
        std::optional<year_month_day> tick_start;
        std::optional<year_month_day> tick_end;
    };
    std::unordered_map<std::string, SymbolBook> book;

    for (size_t i = 0; i < symbol_jobs.size(); ++i) {
        const auto& job = symbol_jobs[i];
        std::vector<int> years = job.years.value_or(get_signal_years(job.symbol));
        std::sort(years.begin(), years.end());

        SymbolBook entry;
        entry.priority = static_cast<int>(i);
        entry.specs = core::data::load_symbol_specs(job.symbol);
        entry.signals_by_date = collect_signals_by_date(job.symbol, years, job.tick_start_date, job.tick_end_date);
        entry.tick_start = job.tick_start_date;
        entry.tick_end = job.tick_end_date;

        if (options.verbose) {
            std::cout << "  " << job.symbol << ": " << entry.signals_by_date.size() << " signal days (priority "
                       << i << ")\n";
        }
        book.emplace(job.symbol, std::move(entry));
    }

    std::set<year_month_day> all_dates_set;
    for (const auto& [sym, b] : book) {
        for (const auto& [date, _] : b.signals_by_date) all_dates_set.insert(date);
    }
    PortfolioBacktestResult result;
    if (all_dates_set.empty()) {
        if (options.verbose) std::cout << "No signals found for any symbol.\n";
        return result;
    }

    std::map<int, std::vector<year_month_day>> dates_by_year;
    for (const auto& d : all_dates_set) dates_by_year[static_cast<int>(d.year())].push_back(d);

    std::unordered_map<std::string, core::data::SymbolSpecs> specs_by_symbol;
    std::unordered_map<std::string, int> priority_by_symbol;
    std::unordered_map<std::string, TickBounds> tick_bounds;
    for (const auto& sym : symbols) {
        const auto& b = book.at(sym);
        specs_by_symbol.emplace(sym, b.specs);
        priority_by_symbol.emplace(sym, b.priority);
        tick_bounds.emplace(sym, TickBounds{b.tick_start, b.tick_end});
    }

    double capital = initial_capital;
    double peak_capital = capital;
    const auto lot_scaling_settings = core::execution::get_lot_scaling_settings(core::config::get_lot_scaling_params());
    int trade_counter = 0;
    bool stopped_early = false;
    std::string stop_reason;
    core::strategy::WeeklyTradeBudget weekly_budget;

    for (const auto& [year, year_dates] : dates_by_year) {
        if (stopped_early) break;

        if (options.verbose) {
            std::cout << "  " << year << ": simulating " << year_dates.size()
                       << " calendar days (weekly tick files load on demand)...\n";
        }

        // Same reason as run_backtest: warm this year's week files in parallel
        // rather than letting the day loop fault them in one at a time. Every
        // symbol goes into ONE pool — prefetching them one symbol at a time
        // made a year boundary cost the sum of the symbols' load times instead
        // of the longest, which is what made portfolio runs stall between years.
        std::vector<core::data::PrefetchRequest> requests;
        requests.reserve(symbols.size());
        for (const auto& sym : symbols) {
            const auto& b = book.at(sym);

            // Only THIS symbol's signal days. year_dates is the union across
            // every symbol, and prefetching that union per symbol read week
            // files a symbol has no signal in — the day loop only ever asks
            // for a symbol on a day it actually signalled, so those reads were
            // pure waste (measured 1053 week reads where 833 were needed).
            std::vector<year_month_day> sym_dates;
            for (const auto& [date, _] : b.signals_by_date) {
                if (static_cast<int>(date.year()) == year) sym_dates.push_back(date);
            }
            if (sym_dates.empty()) continue;

            const std::optional<year_month_day> ystart =
                (b.tick_start.has_value() && static_cast<int>(b.tick_start->year()) == year) ? b.tick_start
                                                                                             : std::nullopt;
            const std::optional<year_month_day> yend =
                (b.tick_end.has_value() && static_cast<int>(b.tick_end->year()) == year) ? b.tick_end : std::nullopt;
            requests.push_back(core::data::PrefetchRequest{sym, std::move(sym_dates), ystart, yend});
        }
        core::data::prefetch_ticks_for_symbols(requests, /*parallel=*/true);

        for (const auto& trade_date : year_dates) {
            if (stopped_early) break;

            std::unordered_map<std::string, std::vector<core::strategy::TradeSignal>> signals_today;
            for (const auto& sym : symbols) {
                const auto& b = book.at(sym);
                const auto sig_it = b.signals_by_date.find(trade_date);
                if (sig_it == b.signals_by_date.end()) continue;
                if (shared_holiday != nullptr && shared_holiday->is_holiday(trade_date, sym)) continue;
                signals_today.emplace(sym, sig_it->second);
            }
            if (signals_today.empty()) continue;

            std::unordered_map<std::string, core::execution::TickArrays> ticks_today;
            std::unordered_map<std::string, std::vector<bool>> news_masks;
            for (const auto& [sym, _] : signals_today) {
                const auto& b = book.at(sym);
                const std::optional<year_month_day> ystart =
                    (b.tick_start.has_value() && static_cast<int>(b.tick_start->year()) == year) ? b.tick_start
                                                                                                    : std::nullopt;
                const std::optional<year_month_day> yend =
                    (b.tick_end.has_value() && static_cast<int>(b.tick_end->year()) == year) ? b.tick_end
                                                                                                : std::nullopt;
                const auto raw_ticks = core::data::get_day_ticks(sym, trade_date, ystart, yend);
                if (raw_ticks.empty()) continue;
                const auto day_ticks = core::execution::to_tick_arrays(raw_ticks);
                if (shared_news != nullptr) {
                    news_masks.emplace(sym, shared_news->mask_blocked(day_ticks.ts_ms, sym));
                }
                ticks_today.emplace(sym, day_ticks);
            }

            // Resolved from capital/peak_capital as of the START of today --
            // see core/execution/lot_scaling.h.
            const double lot_size_multiplier =
                core::execution::lot_scaling_multiplier(lot_scaling_settings, initial_capital, peak_capital, capital);

            auto [day_trades, capital_after_day] =
                run_portfolio_day(trade_date, symbols, signals_today, ticks_today, specs_by_symbol,
                                   priority_by_symbol, tick_bounds, capital, execution_profile, commission_per_lot_usd,
                                   leverage, news_masks, shared_news, &weekly_budget, max_total_signals_per_day,
                                   use_priority, lot_size_multiplier);
            capital = capital_after_day;
            if (day_trades.empty()) continue;

            for (auto& fill : day_trades) {
                ++trade_counter;
                capital = fill.capital_after;
                peak_capital = std::max(peak_capital, capital);

                if (options.verbose) {
                    std::cout << "Trade " << trade_counter << ": " << to_date_string(trade_date) << " " << fill.symbol
                               << " " << fill.signal.direction << " | PnL: " << core::platform::money(fill.pnl) << " | Capital: " << core::platform::money(capital)
                               << " | " << fill.reason << "\n";
                }

                PortfolioTrade trade;
                trade.date = trade_date;
                trade.max_trades_per_week = max_trades_per_week(fill.symbol);
                trade.fill = std::move(fill);
                result.trades.push_back(std::move(trade));

                if (capital <= 0.0) {
                    capital = 0.0;
                    result.trades.back().fill.capital_after = 0.0;
                    stopped_early = true;
                    stop_reason = "Account blown (capital <= 0)";
                    if (options.verbose) std::cout << "\n  BACKTEST HALTED -- " << stop_reason << "\n";
                    break;
                }

                if (max_drawdown_stop < 1.0) {
                    const double current_drawdown = (peak_capital - capital) / peak_capital;
                    if (current_drawdown >= max_drawdown_stop) {
                        stopped_early = true;
                        std::ostringstream reason;
                        reason << "Max drawdown reached (" << std::fixed << std::setprecision(1)
                               << (current_drawdown * 100.0) << "% >= " << (max_drawdown_stop * 100.0) << "%)";
                        stop_reason = reason.str();
                        if (options.verbose) std::cout << "\n  BACKTEST HALTED -- " << stop_reason << "\n";
                        break;
                    }
                }
            }
        }

        if (options.verbose && !stopped_early) std::cout << "  " << year << ": finished.\n";
    }

    if (result.trades.empty()) {
        if (options.verbose) std::cout << "No trades executed (no fills).\n";
        return result;
    }

    std::vector<double> pnl;
    std::vector<year_month_day> trade_dates;
    pnl.reserve(result.trades.size());
    trade_dates.reserve(result.trades.size());
    for (const auto& t : result.trades) {
        pnl.push_back(t.fill.pnl);
        trade_dates.push_back(t.date);
    }

    const int total_trades = static_cast<int>(pnl.size());
    const double win_rate_value = core::metrics::win_rate(pnl);
    const double net_pnl = std::accumulate(pnl.begin(), pnl.end(), 0.0);

    if (options.verbose) {
        std::cout << "\n--- Portfolio Results (" << symbol_jobs.size() << " symbols, shared account) ---\n";
        if (stopped_early) std::cout << "  Stopped early: " << stop_reason << "\n";
        std::cout << "\nTotal filled trades : " << total_trades << "\n";
        std::cout << "Win rate            : " << (win_rate_value * 100.0) << "%\n";
        std::cout << "Net PnL             : " << core::platform::money(net_pnl) << "\n";
        std::cout << "Final capital       : " << core::platform::money(capital) << "\n";
    }

    result.metrics.core = core::metrics::compute_all_metrics(pnl, capital, initial_capital, trade_dates);
    result.metrics.total_trades = total_trades;
    result.metrics.win_rate = win_rate_value;
    result.metrics.final_capital = capital;
    result.metrics.stopped_early = stopped_early;
    result.metrics.stop_reason = stopped_early ? stop_reason : "";

    return result;
}

}  // namespace core::simulation
