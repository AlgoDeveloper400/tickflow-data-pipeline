// Signal-loading check for the ACTIVE strategy (config.json strategy_name -> strategies/<name>/):
// what load_signals() hands the engine must equal what is actually in the signal file.
//
// The oracle is an independent DuckDB query written here (not the provider's own SQL or code): for each
// symbol it reads the raw rows that are actionable (signal BUY/SELL, entry_order_price and stop_loss_price
// present) and compares them, row by row, with the loaded signals: same count, same dates, same entry
// times, same direction, same stop-order price, and stoploss_points == |entry_order_price - stop_loss_price|.
// It also pins the stop-order shape every signal must have (entry "stop" with a price, fixed-time exit,
// positive stop distance).
//
// Data-driven on purpose: no counts are pinned, so signal files can be regenerated freely. With the
// coin-flip baseline on, directions/prices are deliberately randomized, so only row count and dates are
// compared. To test another strategy, change strategy_name in config.json and re-run.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "duckdb.hpp"
#include "nlohmann/json.hpp"

#include "core/config/config_loader.h"
#include "core/pipelines/run_context.h"
#include "core/strategy/active_strategy.h"
#include "core/strategy/coin_flip.h"
#include "core/strategy/strategy.h"
#include "strategies/file_signals/signal_file_io.h"
#include "strategies/file_signals/signal_provider.h"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

namespace {

using core::strategy::TradeSignal;

struct Provider {
    std::string name;
    std::function<std::vector<std::string>()> symbols;
    std::function<std::filesystem::path(const std::string&)> file;
    std::function<std::vector<TradeSignal>(const std::string&)> load;
    std::function<bool(const std::string&)> skip_trade;
};

#define PROVIDER(label, ns)                                                                                      Provider {                                                                                                       label, [] { return strategies::ns::list_signal_symbols(); },                                                     [](const std::string& s) { return strategies::ns::find_signal_file(s); },                                    [](const std::string& s) { return strategies::ns::load_signals(s); },                                        [](const std::string& s) { return strategies::ns::symbol_trading_cfg(s).value("skip_trade", false); }     }

struct Row {
    std::string date;        // yyyy-mm-dd
    std::string entry_time;  // HH:MM:SS
    std::string direction;   // buy / sell
    double entry_price;
    double stop_distance;
    std::string window;  // unused
    bool operator<(const Row& o) const {
        return std::tie(date, entry_time, direction, entry_price) < std::tie(o.date, o.entry_time, o.direction, o.entry_price);
    }
};

std::vector<Row> rows_from_file(const std::filesystem::path& file) {
    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);
    const std::string sql =
        "SELECT strftime(CAST(date AS DATE), '%Y-%m-%d'), lower(trim(CAST(entry_time AS VARCHAR))), "
        "lower(trim(CAST(signal AS VARCHAR))), entry_order_price, stop_loss_price, "
        "'' FROM '" +
        file.generic_string() +
        "' WHERE date IS NOT NULL AND lower(trim(CAST(signal AS VARCHAR))) IN ('buy', 'sell') "
        "AND entry_order_price IS NOT NULL AND stop_loss_price IS NOT NULL";
    auto result = con.Query(sql);
    if (result->HasError()) throw std::runtime_error("oracle query failed: " + result->GetError());
    std::vector<Row> out;
    for (auto& r : *result) {
        const double entry = r.GetValue<double>(3);
        out.push_back({r.GetValue<std::string>(0), r.GetValue<std::string>(1), r.GetValue<std::string>(2), entry,
                       std::abs(entry - r.GetValue<double>(4)), r.GetValue<std::string>(5)});
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<Row> rows_from_signals(const std::vector<TradeSignal>& signals) {
    std::vector<Row> out;
    for (const auto& s : signals) {
        out.push_back({testutil::to_str(s.date), s.entry_rule.start_time, s.direction, s.entry_rule.price.value_or(-1.0),
                       s.stoploss_points.value_or(-1.0)});
    }
    std::sort(out.begin(), out.end());
    return out;
}


std::set<std::string> upper_list(const nlohmann::json& raw) {
    std::set<std::string> out;
    auto add = [&](std::string x) {
        x.erase(0, x.find_first_not_of(" 	"));
        x.erase(x.find_last_not_of(" 	") + 1);
        std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
        if (!x.empty()) out.insert(x);
    };
    if (raw.is_string()) {
        const std::string str = raw.get<std::string>();
        size_t pos = 0;
        while (pos <= str.size()) {
            const size_t comma = str.find(',', pos);
            add(str.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else if (raw.is_array()) {
        for (const auto& v : raw) add(v.get<std::string>());
    }
    return out;
}

}  // namespace

int run_strategy_signals_regression_check() {
    testutil::Suite t("strategy_signals", "signal loading vs raw signal files, every registered strategy");
    const bool randomized = core::strategy::coin_flip::enabled();
    if (randomized) {
        t.note("coin_flip_baseline.enabled=true: directions/prices are randomized on purpose, so only row count "
               "and dates are compared");
    }

    const std::vector<Provider> providers = {
        PROVIDER(core::config::get_strategy_name(), file_signals),
    };

    for (const auto& p : providers) {
        const auto symbols = p.symbols();
        t.check(!symbols.empty(), p.name + ": at least one signal symbol found under its signal_root");
        for (const auto& symbol : symbols) {
            const std::string tag = p.name + "/" + symbol + ": ";
            if (p.skip_trade(symbol)) {
                t.eq(p.load(symbol).size(), size_t{0}, tag + "skip_trade=true loads no signals");
                continue;
            }

            std::vector<Row> want;
            std::vector<TradeSignal> signals;
            try {
                want = rows_from_file(p.file(symbol));
                signals = p.load(symbol);
            } catch (const std::exception& e) {
                t.check(false, tag + "load/oracle threw: " + e.what());
                continue;
            }
            const auto got = rows_from_signals(signals);

            t.eq(got.size(), want.size(), tag + "signal count equals actionable rows in the file");
            if (got.size() != want.size()) continue;

            bool same_dates = true, same_times = true, same_dir = true, same_price = true, same_stop = true;
            for (size_t i = 0; i < got.size(); ++i) {
                same_dates = same_dates && got[i].date == want[i].date;
                if (randomized) continue;
                same_times = same_times && got[i].entry_time == want[i].entry_time;
                same_dir = same_dir && got[i].direction == want[i].direction;
                same_price = same_price && std::abs(got[i].entry_price - want[i].entry_price) < 1e-9;
                same_stop = same_stop && std::abs(got[i].stop_distance - want[i].stop_distance) < 1e-9;
            }
            if (randomized) {
                // Rows sorted differently after a flip, so compare the date multiset only.
                std::vector<std::string> gd, wd;
                for (const auto& r : got) gd.push_back(r.date);
                for (const auto& r : want) wd.push_back(r.date);
                std::sort(gd.begin(), gd.end());
                std::sort(wd.begin(), wd.end());
                t.check(gd == wd, tag + "signal dates equal the file's actionable dates");
            } else {
                t.check(same_dates, tag + "every signal date matches the file");
                t.check(same_times, tag + "every entry_time matches the file");
                t.check(same_dir, tag + "every direction matches the file's BUY/SELL");
                t.check(same_price, tag + "every stop-order entry price equals entry_order_price");
                t.check(same_stop, tag + "stoploss_points equals |entry_order_price - stop_loss_price|");
            }

            // Shape every stop-order signal must have, regardless of randomization.
            bool shape_ok = true;
            for (const auto& s : signals) {
                shape_ok = shape_ok && s.entry_rule.type == "stop" && s.entry_rule.price.has_value() &&
                           s.exit_rule.type == "fixed_time" && s.stoploss_points.has_value() && *s.stoploss_points > 0.0 &&
                           (s.direction == "buy" || s.direction == "sell") && s.metadata.has_value();
            }
            t.check(shape_ok, tag + "every signal is a stop entry with a price, fixed-time exit, stoploss_points > 0");
        }
    }

    // The shared multi_asset.symbols list is resolved against the ACTIVE strategy: every symbol it hands
    // back has signals for that strategy (a configured symbol without a signal file is skipped with a
    // warning, not fatal -- that is how a new symbol can be added for one strategy before the others).
    {
        const auto resolved = core::pipelines::forced_multi_asset_symbols();
        bool all_have_signals = true;
        for (const auto& sym : resolved) {
            all_have_signals = all_have_signals && !core::strategy::get_signal_years(sym).empty();
        }
        t.check(all_have_signals, "forced_multi_asset_symbols() returns only symbols the active strategy has signals for");
        // ... and none the active strategy's OWN exclusion list names (that list replaces the root one for it)
        std::ifstream sf(std::string(PROJECT_ROOT_DIR) + "/strategies/" + core::config::get_strategy_name() + "/config.json");
        nlohmann::json scfg;
        sf >> scfg;
        if (scfg.contains("exclude_symbols") && !scfg["exclude_symbols"].is_null()) {
            const auto own = upper_list(scfg["exclude_symbols"]);
            bool none_excluded = true;
            for (auto sym : resolved) {
                std::transform(sym.begin(), sym.end(), sym.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
                none_excluded = none_excluded && !own.contains(sym);
            }
            t.check(none_excluded, "forced_multi_asset_symbols() honours the active strategy's own exclude_symbols");
        }
        t.check(core::strategy::get_signal_years("NO_SUCH_SYMBOL_XYZ").empty(),
                "a symbol with no signal file reports no signal years (and does not throw)");
    }
    return t.finish();
}
