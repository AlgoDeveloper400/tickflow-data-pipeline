#include "core/news/news_module.h"

#include <algorithm>
#include <format>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "duckdb.hpp"

#include "core/config/config_loader.h"

namespace core::news {

namespace fs = std::filesystem;

namespace {

std::string to_upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return s;
}
std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}
std::string to_upper_trim(const std::string& value) {
    size_t start = value.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) return "";
    size_t end = value.find_last_not_of(" \t\n\r");
    return to_upper(value.substr(start, end - start + 1));
}

const std::unordered_set<std::string> kValidImpacts = {"high", "medium", "low", "none"};

std::string normalize_impact(const std::string& value) {
    const std::string s = to_lower(value);
    size_t start = s.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) return "none";
    size_t end = s.find_last_not_of(" \t\n\r");
    const std::string trimmed = s.substr(start, end - start + 1);
    return kValidImpacts.contains(trimmed) ? trimmed : "none";
}

std::vector<std::string> normalize_impacts(const std::vector<std::string>& impacts) {
    std::vector<std::string> out;
    for (const auto& item : impacts) {
        const std::string norm = normalize_impact(item);
        if (norm != "none" && std::find(out.begin(), out.end(), norm) == out.end()) {
            out.push_back(norm);
        }
    }
    if (out.empty()) out.push_back("high");
    return out;
}

duckdb::Connection make_connection() {
    static duckdb::DuckDB db(nullptr);
    return duckdb::Connection(db);
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> merge_intervals(std::vector<int64_t> starts,
                                                                        std::vector<int64_t> ends) {
    if (starts.empty()) return {{}, {}};
    std::vector<size_t> order(starts.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return starts[a] < starts[b]; });

    std::vector<int64_t> merged_s{starts[order[0]]};
    std::vector<int64_t> merged_e{ends[order[0]]};
    for (size_t i = 1; i < order.size(); ++i) {
        const int64_t s = starts[order[i]];
        const int64_t e = ends[order[i]];
        if (s <= merged_e.back()) {
            if (e > merged_e.back()) merged_e.back() = e;
        } else {
            merged_s.push_back(s);
            merged_e.push_back(e);
        }
    }
    return {merged_s, merged_e};
}

}  // namespace

NewsFilter::NewsFilter(fs::path news_root, double minutes_before, double minutes_after,
                        std::vector<std::string> blocked_impacts,
                        std::unordered_map<std::string, std::vector<std::string>> symbol_currency_map,
                        double tz_shift_minutes, bool block_holidays)
    : news_root_(std::move(news_root)),
      minutes_before_(minutes_before),
      minutes_after_(minutes_after),
      blocked_impacts_(normalize_impacts(blocked_impacts)),
      tz_shift_minutes_(tz_shift_minutes),
      block_holidays_(block_holidays) {
    if (!fs::is_directory(news_root_)) {
        throw std::runtime_error("News root not found: " + news_root_.string());
    }
    for (auto& [k, v] : symbol_currency_map) {
        std::vector<std::string> upper_v;
        for (auto& c : v) upper_v.push_back(to_upper(c));
        symbol_currency_map_.emplace(to_upper(k), std::move(upper_v));
    }

    for (const auto& entry : fs::directory_iterator(news_root_)) {
        if (!entry.is_directory()) continue;
        const std::string code = to_upper_trim(entry.path().filename().string());
        if (code == "ALL") continue;
        bool has_parquet = false;
        for (const auto& f : fs::directory_iterator(entry.path())) {
            if (f.is_regular_file() && f.path().extension() == ".parquet") {
                has_parquet = true;
                break;
            }
        }
        if (has_parquet) available_.insert(code);
    }
}

NewsFilter NewsFilter::from_config() {
    const auto& news_cfg = core::config::get_news_params();
    if (!news_cfg.contains("news_root")) {
        throw std::runtime_error("NewsFilter::from_config: config.json 'news' section missing 'news_root'");
    }

    std::unordered_map<std::string, std::vector<std::string>> map;
    if (news_cfg.contains("symbol_currency_map") && news_cfg["symbol_currency_map"].is_object()) {
        for (const auto& [key, value] : news_cfg["symbol_currency_map"].items()) {
            std::vector<std::string> currencies;
            if (value.is_array()) {
                for (const auto& c : value) currencies.push_back(c.get<std::string>());
            }
            map.emplace(key, std::move(currencies));
        }
    }

    std::vector<std::string> blocked_impacts = {"high"};
    if (news_cfg.contains("blocked_impacts") && news_cfg["blocked_impacts"].is_array()) {
        blocked_impacts.clear();
        for (const auto& v : news_cfg["blocked_impacts"]) blocked_impacts.push_back(v.get<std::string>());
    }

    return NewsFilter(fs::path(news_cfg["news_root"].get<std::string>()), news_cfg.value("minutes_before", 15.0),
                       news_cfg.value("minutes_after", 15.0), blocked_impacts, std::move(map),
                       news_cfg.value("tz_shift_minutes", 0.0), news_cfg.value("block_holidays", false));
}

std::vector<std::string> NewsFilter::available_currencies() const {
    std::vector<std::string> out(available_.begin(), available_.end());
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> NewsFilter::currencies_for_symbol(const std::string& symbol) const {
    const std::string sym = to_upper_trim(symbol);

    if (auto it = symbol_currency_map_.find(sym); it != symbol_currency_map_.end()) {
        std::vector<std::string> out;
        for (const auto& c : it->second) {
            if (available_.contains(c)) out.push_back(c);
        }
        return out;
    }

    std::vector<std::string> matched;
    for (const auto& code : available_) {
        if (sym.find(code) != std::string::npos) matched.push_back(code);
    }
    if (matched.empty() && sym.size() >= 3 && sym.substr(sym.size() - 3) == "USD" && available_.contains("USD")) {
        matched = {"USD"};
    }

    std::sort(matched.begin(), matched.end(), [&](const std::string& a, const std::string& b) {
        const auto pa = sym.find(a);
        const auto pb = sym.find(b);
        if (pa != pb) return pa < pb;
        return a < b;
    });
    matched.erase(std::unique(matched.begin(), matched.end()), matched.end());
    return matched;
}

void NewsFilter::warm_currency_intervals(const std::string& currency) const { intervals_for_currency(currency); }

const std::pair<std::vector<int64_t>, std::vector<int64_t>>& NewsFilter::intervals_for_currency(
    const std::string& currency) const {
    const std::string cur = to_upper(currency);
    if (auto it = currency_intervals_.find(cur); it != currency_intervals_.end()) {
        return it->second;
    }

    std::vector<int64_t> starts, ends;
    fs::path path = news_root_ / cur / (cur + ".parquet");
    if (!fs::exists(path)) {
        const fs::path dir = news_root_ / cur;
        if (fs::is_directory(dir)) {
            for (const auto& f : fs::directory_iterator(dir)) {
                if (f.is_regular_file() && f.path().extension() == ".parquet") {
                    path = f.path();
                    break;
                }
            }
        }
    }

    if (fs::exists(path)) {
        std::ostringstream impact_list;
        for (size_t i = 0; i < blocked_impacts_.size(); ++i) {
            if (i > 0) impact_list << ", ";
            impact_list << "'" << blocked_impacts_[i] << "'";
        }

        const std::string holiday_clause = block_holidays_ ? " OR COALESCE(IsHoliday, false)" : "";
        // Date is text ("10 January 2007"); Time is DuckDB's native TIME WITH
        // TIME ZONE (e.g. "17:00:00+00") — always +00 in this dataset, so
        // casting it down to a plain TIME keeps the same hour/minute/second
        // (matching Python's naive-clock treatment, which never sees a
        // non-UTC offset in this data either). DATE + TIME -> TIMESTAMP.
        const std::string event_ts_expr =
            "(try_strptime(TRIM(CAST(Date AS VARCHAR)), '%d %B %Y')::DATE + CAST(Time AS TIME))";
        const auto query = std::format(
            "SELECT epoch_ms({0}) AS event_ms "
            "FROM '{1}' "
            "WHERE {0} IS NOT NULL "
            "AND (LOWER(TRIM(CAST(Impact AS VARCHAR))) IN ({2}){3})",
            event_ts_expr, path.generic_string(), impact_list.str(), holiday_clause);

        auto con = make_connection();
        auto result = con.Query(query);
        if (!result->HasError()) {
            const int64_t before_ms = static_cast<int64_t>(std::llround(minutes_before_)) * 60000;
            const int64_t after_ms = static_cast<int64_t>(std::llround(minutes_after_)) * 60000;
            const int64_t shift_ms = static_cast<int64_t>(std::llround(tz_shift_minutes_ * 60000));
            for (auto& row : *result) {
                if (row.IsNull(0)) continue;
                const int64_t center_ms = row.GetValue<int64_t>(0) + shift_ms;
                starts.push_back(center_ms - before_ms);
                ends.push_back(center_ms + after_ms);
            }
        }
    }

    auto [it, _] = currency_intervals_.emplace(cur, merge_intervals(std::move(starts), std::move(ends)));
    return it->second;
}

const std::pair<std::vector<int64_t>, std::vector<int64_t>>& NewsFilter::intervals_for_symbol(
    const std::string& symbol) const {
    const auto currencies = currencies_for_symbol(symbol);
    std::string key;
    for (const auto& c : currencies) key += c + ",";  // order-independent enough: currencies_for_symbol is deterministic

    if (auto it = symbol_intervals_.find(key); it != symbol_intervals_.end()) {
        return it->second;
    }

    std::vector<int64_t> all_starts, all_ends;
    for (const auto& cur : currencies) {
        const auto& [s, e] = intervals_for_currency(cur);
        all_starts.insert(all_starts.end(), s.begin(), s.end());
        all_ends.insert(all_ends.end(), e.begin(), e.end());
    }

    auto [it, _] = symbol_intervals_.emplace(key, merge_intervals(std::move(all_starts), std::move(all_ends)));
    return it->second;
}

bool NewsFilter::is_blocked(int64_t timestamp_ms, const std::string& symbol) const {
    const auto& [starts, ends] = intervals_for_symbol(symbol);
    if (starts.empty()) return false;
    const auto it = std::upper_bound(starts.begin(), starts.end(), timestamp_ms);
    const int pos = static_cast<int>(it - starts.begin()) - 1;
    return pos >= 0 && timestamp_ms <= ends[pos];
}

std::vector<bool> NewsFilter::mask_blocked(const std::vector<int64_t>& timestamps_ms, const std::string& symbol) const {
    const auto& [starts, ends] = intervals_for_symbol(symbol);
    std::vector<bool> out(timestamps_ms.size(), false);
    if (starts.empty()) return out;
    for (size_t i = 0; i < timestamps_ms.size(); ++i) {
        const auto it = std::upper_bound(starts.begin(), starts.end(), timestamps_ms[i]);
        const int pos = static_cast<int>(it - starts.begin()) - 1;
        out[i] = pos >= 0 && timestamps_ms[i] <= ends[pos];
    }
    return out;
}

namespace {
std::optional<NewsFilter>& shared_filter_storage() {
    static std::optional<NewsFilter> instance;
    return instance;
}
}  // namespace

NewsFilter* get_shared_news_filter() {
    if (!core::config::get_news_params().value("enabled", false)) {
        return nullptr;
    }
    auto& storage = shared_filter_storage();
    if (!storage.has_value()) {
        storage.emplace(NewsFilter::from_config());
    }
    return &(*storage);
}

void clear_shared_news_filter() { shared_filter_storage().reset(); }

}  // namespace core::news
