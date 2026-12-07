// News-blackout and market-holiday filters (core/news/) on every symbol the
// engine supports, including the forex pairs added 2026-10-11 (EURUSD, GBPUSD,
// USDJPY, USDZAR). A forex pair must be filtered by BOTH legs' calendars
// (EURUSD = EUR + USD); the four original USD-only instruments must be
// unchanged by that.
//
// Oracle: this file re-reads the same parquet calendars itself, with its own
// DuckDB connection and its own brute-force "is any event/holiday within the
// window?" logic, and compares the filters' answers against it -- the filters
// are never compared against themselves. The symbol -> currency map is taken
// from config.json (that is the thing being verified); the blackout window,
// impacts and timezone are passed explicitly so the check doesn't depend on
// the news.enabled / minutes_* switches the user flips for backtests.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "duckdb.hpp"

#include "core/config/config_loader.h"
#include "core/news/holiday_module.h"
#include "core/news/news_module.h"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

namespace {

namespace fs = std::filesystem;
using namespace std::chrono;

const std::vector<std::string> kSymbols = {"BTCUSD", "XAUUSD", "US30",   "US2000",
                                           "EURUSD", "GBPUSD", "USDJPY", "USDZAR"};

// Hand-written, NOT read back from config.json: what each symbol's calendars must be.
const std::map<std::string, std::vector<std::string>> kExpectedCurrencies = {
    {"BTCUSD", {"USD"}},        {"XAUUSD", {"USD"}},        {"US30", {"USD"}},
    {"US2000", {"USD"}},        {"EURUSD", {"EUR", "USD"}}, {"GBPUSD", {"GBP", "USD"}},
    {"USDJPY", {"USD", "JPY"}}, {"USDZAR", {"USD", "ZAR"}}};

fs::path calendar_file(const fs::path& root, const std::string& cur) { return root / cur / (cur + ".parquet"); }

// Independent read: epoch-ms of every event of `cur` whose impact is `impact`.
std::vector<int64_t> event_times_ms(duckdb::Connection& con, const fs::path& root, const std::string& cur,
                                    const std::string& impact) {
    const auto q = std::format(
        "SELECT epoch_ms(CAST(strptime(TRIM(CAST(Date AS VARCHAR)), '%d %B %Y') AS DATE) + CAST(Time AS TIME)) "
        "FROM '{}' WHERE Time IS NOT NULL AND LOWER(TRIM(CAST(Impact AS VARCHAR))) = '{}' ORDER BY 1",
        calendar_file(root, cur).generic_string(), impact);
    auto result = con.Query(q);
    std::vector<int64_t> out;
    if (result->HasError()) return out;
    for (auto& row : *result) {
        if (!row.IsNull(0)) out.push_back(row.GetValue<int64_t>(0));
    }
    return out;
}

std::set<int> holiday_epoch_days(duckdb::Connection& con, const fs::path& root, const std::string& cur) {
    const auto q = std::format(
        "SELECT DISTINCT (CAST(strptime(TRIM(CAST(Date AS VARCHAR)), '%d %B %Y') AS DATE) - DATE '1970-01-01') "
        "FROM '{}' WHERE Date IS NOT NULL",
        calendar_file(root, cur).generic_string());
    auto result = con.Query(q);
    std::set<int> out;
    if (result->HasError()) return out;
    for (auto& row : *result) {
        if (!row.IsNull(0)) out.insert(row.GetValue<int>(0));
    }
    return out;
}

// True iff some event e has e-before <= t <= e+after (both ends inclusive, as the filter treats them).
bool oracle_blocked(const std::vector<int64_t>& sorted_events, int64_t t, int64_t before_ms, int64_t after_ms) {
    // Candidate events satisfy t-after <= e <= t+before.
    auto it = std::lower_bound(sorted_events.begin(), sorted_events.end(), t - after_ms);
    return it != sorted_events.end() && *it <= t + before_ms;
}

std::vector<int64_t> union_sorted(const std::vector<std::vector<int64_t>>& lists) {
    std::vector<int64_t> all;
    for (const auto& l : lists) all.insert(all.end(), l.begin(), l.end());
    std::sort(all.begin(), all.end());
    return all;
}

// Every `step`-th element, so each calendar is sampled across its whole history.
std::vector<int64_t> sample(const std::vector<int64_t>& v, size_t max_n) {
    std::vector<int64_t> out;
    if (v.empty()) return out;
    const size_t step = std::max<size_t>(1, v.size() / max_n);
    for (size_t i = 0; i < v.size(); i += step) out.push_back(v[i]);
    return out;
}

}  // namespace

int run_news_holiday_regression_check() {
    testutil::Suite t("news_holiday", "news + holiday filters on every symbol, incl. EURUSD/GBPUSD/USDJPY/USDZAR");

    const auto& news_cfg = core::config::get_news_params();
    const auto& hol_cfg = core::config::get_holiday_params();
    const fs::path news_root = news_cfg["news_root"].get<std::string>();
    const fs::path holiday_root = hol_cfg["holiday_root"].get<std::string>();

    // ---- 1. config.json maps every symbol to the right calendars ----------------------------
    const auto news_filter_cfg = core::news::NewsFilter::from_config();
    const auto holiday_filter_cfg = core::news::HolidayFilter::from_config();
    for (const auto& sym : kSymbols) {
        const auto& want = kExpectedCurrencies.at(sym);
        t.check(news_filter_cfg.currencies_for_symbol(sym) == want, "news currencies for " + sym);
        t.check(holiday_filter_cfg.currencies_for_symbol(sym) == want, "holiday currencies for " + sym);
    }

    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);

    // ---- 2. holidays: every day 2017..2026, every symbol, vs the independent union ------------
    {
        std::map<std::string, std::set<int>> by_cur;
        for (const char* c : {"USD", "EUR", "GBP", "JPY", "ZAR"}) by_cur[c] = holiday_epoch_days(con, holiday_root, c);
        for (const auto& [c, days_set] : by_cur) t.check(!days_set.empty(), "holiday calendar loaded for " + c);

        for (const auto& sym : kSymbols) {
            std::set<int> oracle;
            for (const auto& c : kExpectedCurrencies.at(sym)) oracle.insert(by_cur[c].begin(), by_cur[c].end());
            int mismatches = 0, holidays_seen = 0;
            for (sys_days d = sys_days{year{2017} / 1 / 1}; d <= sys_days{year{2026} / 12 / 31}; d += days{1}) {
                const bool want = oracle.contains(static_cast<int>(d.time_since_epoch().count()));
                const bool got = holiday_filter_cfg.is_holiday(year_month_day{d}, sym);
                holidays_seen += want ? 1 : 0;
                if (got != want) ++mismatches;
            }
            t.eq(mismatches, 0, "holiday filter matches independent calendar on every day, " + sym);
            t.check(holidays_seen > 0, "at least one holiday exists in range for " + sym);
        }

        // Hand anchors (real dates): a leg's holiday blocks only the pairs containing that leg.
        using testutil::ymd;
        t.check(holiday_filter_cfg.is_holiday(ymd(2024, 12, 25), "EURUSD"), "Christmas 2024 blocks EURUSD");
        t.check(holiday_filter_cfg.is_holiday(ymd(2024, 12, 26), "GBPUSD"), "Boxing Day 2024 blocks GBPUSD (GBP leg)");
        t.check(!holiday_filter_cfg.is_holiday(ymd(2024, 12, 26), "US30"), "Boxing Day 2024 does not block US30");
        t.check(holiday_filter_cfg.is_holiday(ymd(2024, 7, 15), "USDJPY"), "Marine Day 2024 blocks USDJPY (JPY leg)");
        t.check(!holiday_filter_cfg.is_holiday(ymd(2024, 7, 15), "EURUSD"), "Marine Day 2024 does not block EURUSD");
        t.check(holiday_filter_cfg.is_holiday(ymd(2024, 9, 24), "USDZAR"), "Heritage Day 2024 blocks USDZAR (ZAR leg)");
        t.check(!holiday_filter_cfg.is_holiday(ymd(2024, 9, 24), "XAUUSD"), "Heritage Day 2024 does not block XAUUSD");
        t.check(holiday_filter_cfg.is_holiday(ymd(2024, 7, 4), "USDJPY"), "US Independence Day blocks USDJPY (USD leg)");
    }

    // ---- 3. news blackout: boundary probes around real events, every symbol -------------------
    constexpr double kMinutes = 10.0;
    const int64_t win_ms = static_cast<int64_t>(kMinutes) * 60000;
    std::unordered_map<std::string, std::vector<std::string>> cfg_map;
    for (const auto& [k, v] : news_cfg["symbol_currency_map"].items()) cfg_map[k] = v.get<std::vector<std::string>>();

    auto run_impact = [&](const std::string& impact) {
        const core::news::NewsFilter filter(news_root, kMinutes, kMinutes, {impact}, cfg_map, 0.0, false);
        std::map<std::string, std::vector<int64_t>> events;
        for (const char* c : {"USD", "EUR", "GBP", "JPY", "ZAR"}) events[c] = event_times_ms(con, news_root, c, impact);

        for (const auto& sym : kSymbols) {
            std::vector<std::vector<int64_t>> parts;
            for (const auto& c : kExpectedCurrencies.at(sym)) parts.push_back(events[c]);
            const auto oracle_events = union_sorted(parts);

            // Probes: around sampled events of EVERY calendar (so a symbol is also probed at moments that
            // are another currency's event -- it must NOT be blocked by a leg it doesn't have).
            std::vector<std::vector<int64_t>> all_parts;
            for (auto& [c, ev] : events) all_parts.push_back(sample(ev, 120));
            int mismatches = 0, blocked_probes = 0, probes = 0;
            for (int64_t e : union_sorted(all_parts)) {
                for (int64_t t_probe : {e - win_ms - 1, e - win_ms, e, e + win_ms, e + win_ms + 1}) {
                    const bool want = oracle_blocked(oracle_events, t_probe, win_ms, win_ms);
                    const bool got = filter.is_blocked(t_probe, sym);
                    ++probes;
                    blocked_probes += want ? 1 : 0;
                    if (got != want) ++mismatches;
                }
            }
            t.eq(mismatches, 0, "news blackout (" + impact + ") matches independent oracle at " +
                                     std::to_string(probes) + " probes, " + sym);
            t.check(blocked_probes > 0 || oracle_events.empty(), "some probes land in a blackout for " + sym + " (" + impact + ")");
        }
        return events;
    };

    const auto high = run_impact("high");
    // ZAR carries no 'high' events at all in this dataset, so a high-impact-only filter does nothing on the ZAR
    // leg -- USDZAR then behaves exactly like a USD-only symbol. 'medium' proves the ZAR leg itself loads and blocks.
    const auto medium = run_impact("medium");
    t.check(!medium.at("ZAR").empty(), "ZAR calendar has medium-impact events (so the ZAR leg can be exercised)");
    t.note("ZAR high-impact events in dataset: " + std::to_string(high.at("ZAR").size()) +
           " (high-only news filtering has no effect on the ZAR leg of USDZAR).");
    if (!high.at("GBP").empty()) {
        const auto last = high.at("GBP").back();
        t.note("GBP news calendar's last high-impact event: " +
               testutil::to_str(year_month_day{floor<days>(sys_time<milliseconds>{milliseconds{last}})}) +
               " (GBPUSD news filtering is USD-only after that).");
    }
    return t.finish();
}
