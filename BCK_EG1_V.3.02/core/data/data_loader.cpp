#include "core/data/data_loader.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <format>
#include <future>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>

#include "duckdb.hpp"

#include "core/config/config_loader.h"
#include "core/data/iso_calendar.h"

namespace core::data {

namespace {

namespace fs = std::filesystem;
using std::chrono::day;
using std::chrono::month;
using std::chrono::sys_days;
using std::chrono::year;
using std::chrono::year_month_day;

constexpr size_t kMaxPrefetchWorkers = 8;  // matches Python's _MAX_PREFETCH_WORKERS

// The DuckDB database handle is cheap to share across threads (it's just
// storage/catalog state); a duckdb::Connection is NOT — each thread gets its
// own connection to this shared database instead of sharing one Connection.
duckdb::DuckDB& db_instance() {
    static duckdb::DuckDB db(nullptr);
    return db;
}

// --- specs cache (single-threaded caller only — load_symbol_specs is never
// called from the prefetch thread pool) --------------------------------

std::unordered_map<std::string, SymbolSpecs>& specs_cache() {
    static std::unordered_map<std::string, SymbolSpecs> cache;
    return cache;
}


fs::path week_file_path(const std::string& tick_root, const std::string& symbol, int iso_year, unsigned iso_week) {
    return fs::path(tick_root) / symbol / std::to_string(iso_year) /
           std::format("week_{}_W{:02d}.parquet", iso_year, iso_week);
}

// --- tick week cache (mutex-guarded — read/written from prefetch's thread
// pool as well as the calling thread) -------------------------------------

struct WeekKey {
    std::string symbol;
    int iso_year;
    unsigned iso_week;

    bool operator==(const WeekKey&) const = default;
};

struct WeekKeyHash {
    size_t operator()(const WeekKey& k) const {
        const size_t h1 = std::hash<std::string>{}(k.symbol);
        const size_t h2 = std::hash<int>{}(k.iso_year);
        const size_t h3 = std::hash<unsigned>{}(k.iso_week);
        return h1 ^ (h2 << 1) ^ (h3 << 2);
    }
};

using DayTicks = std::map<year_month_day, std::vector<Tick>>;

std::mutex& week_cache_mutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<WeekKey, DayTicks, WeekKeyHash>& week_tick_cache() {
    static std::unordered_map<WeekKey, DayTicks, WeekKeyHash> cache;
    return cache;
}

// Reads one ISO-week parquet file in full and splits it into per-day tick
// vectors. Returns an empty map if the file doesn't exist or has no rows —
// same "quietly empty" behaviour as the Python version. Opens its own DuckDB
// connection so it's safe to call from multiple threads at once.
DayTicks read_week_parquet(const fs::path& path) {
    DayTicks out;
    if (!fs::exists(path)) {
        return out;
    }

    // Only the three raw columns are read: the calendar date is derived from
    // ts_ms below instead of making DuckDB compute and sort three extra
    // EXTRACT columns per row. The explicit CASTs pin the physical column
    // types so the flat-vector reads below are guaranteed to match.
    const std::string select = std::format(
        "SELECT CAST(epoch_ms(DateTime) AS BIGINT) AS ts_ms, "
        "CAST(Bid AS DOUBLE) AS bid, CAST(Ask AS DOUBLE) AS ask "
        "FROM '{}'",
        path.generic_string());

    // Chunk-at-a-time columnar reads. The row-wise iterator boxes every single
    // cell into a duckdb::Value, which on multi-million-row week files cost
    // more than everything else in the engine combined.
    //
    // With require_unique_order set, this bails out the moment two timestamps
    // are not strictly increasing — see the fast path below.
    const auto consume = [](duckdb::QueryResult& result, DayTicks& dest, bool require_unique_order) -> bool {
        int64_t current_day = std::numeric_limits<int64_t>::min();
        int64_t previous_ts = std::numeric_limits<int64_t>::min();
        std::vector<Tick>* current_bucket = nullptr;

        while (auto chunk = result.Fetch()) {
            const auto rows = chunk->size();
            if (rows == 0) break;
            chunk->Flatten();
            const auto* ts = duckdb::FlatVector::GetData<int64_t>(chunk->data[0]);
            const auto* bid = duckdb::FlatVector::GetData<double>(chunk->data[1]);
            const auto* ask = duckdb::FlatVector::GetData<double>(chunk->data[2]);

            for (duckdb::idx_t i = 0; i < rows; ++i) {
                if (require_unique_order && ts[i] <= previous_ts) return false;
                previous_ts = ts[i];

                // Same value EXTRACT(year/month/day FROM DateTime) produced:
                // DuckDB TIMESTAMP is timezone-naive, so epoch_ms and the
                // calendar fields describe the same wall clock. floor() keeps
                // pre-1970 timestamps on the correct day.
                const int64_t day_number =
                    std::chrono::floor<std::chrono::days>(std::chrono::milliseconds{ts[i]}).count();
                if (day_number != current_day) {
                    current_day = day_number;
                    current_bucket = &dest[year_month_day{sys_days{std::chrono::days{day_number}}}];
                }
                current_bucket->push_back(Tick{ts[i], bid[i], ask[i]});
            }
        }
        return true;
    };

    duckdb::Connection con(db_instance());

    // Fast path: read in file order and require the timestamps to arrive
    // strictly increasing. When they do, the sort order is *uniquely*
    // determined, so this is necessarily the same result ORDER BY would have
    // produced — no assumption about DuckDB's tie-breaking needed. Nearly every
    // week file qualifies, and skipping the sort measured ~1.8x faster.
    auto unordered = con.Query(select);
    if (unordered->HasError()) {
        // Matches Python's _load_week: a bad/corrupt file yields an empty
        // result rather than propagating the read error.
        return out;
    }
    if (consume(*unordered, out, /*require_unique_order=*/true)) {
        return out;
    }

    // Duplicate timestamps or genuinely out-of-order rows (real: XAUUSD
    // week_2026_W01 has both). Tie order is then not uniquely determined, so
    // defer to the ordered query — byte-for-byte what this function always did.
    out.clear();
    auto ordered = con.Query(select + " ORDER BY DateTime");
    if (ordered->HasError()) {
        return DayTicks{};
    }
    consume(*ordered, out, /*require_unique_order=*/false);
    return out;
}

// Loads one ISO week (cache hit or disk read) and returns a reference to its
// cached entry. Safe to call concurrently for different weeks — the file
// read happens outside the lock, and std::unordered_map guarantees element
// references stay valid across further inserts (only erase invalidates them,
// and this cache is only ever fully cleared, never erased element-by-element).
const DayTicks& load_week(const std::string& symbol, int iso_year, unsigned iso_week) {
    const WeekKey key{symbol, iso_year, iso_week};

    {
        std::lock_guard<std::mutex> lock(week_cache_mutex());
        if (auto it = week_tick_cache().find(key); it != week_tick_cache().end()) {
            return it->second;
        }
    }

    const auto tick_root = config::get_paths().tick_root;
    const auto path = week_file_path(tick_root, symbol, iso_year, iso_week);
    DayTicks loaded = read_week_parquet(path);

    std::lock_guard<std::mutex> lock(week_cache_mutex());
    // try_emplace: if another thread loaded the same week meanwhile, keep
    // its result rather than overwriting (avoids a torn/duplicate insert).
    auto [it, inserted] = week_tick_cache().try_emplace(key, std::move(loaded));
    return it->second;
}

bool is_week_cached(const std::string& symbol, int iso_year, unsigned iso_week) {
    const WeekKey key{symbol, iso_year, iso_week};
    std::lock_guard<std::mutex> lock(week_cache_mutex());
    return week_tick_cache().contains(key);
}

std::vector<year_month_day> enumerate_year_dates(int year_val,
                                                  std::optional<year_month_day> start_date,
                                                  std::optional<year_month_day> end_date) {
    using namespace std::chrono;

    const sys_days year_start{year{year_val} / January / 1};
    const sys_days year_end{year{year_val} / December / 31};

    sys_days lo = year_start;
    if (start_date) {
        lo = std::max(sys_days{*start_date}, year_start);
    }
    sys_days hi = year_end;
    if (end_date) {
        hi = std::min(sys_days{*end_date}, year_end);
    }

    std::vector<year_month_day> out;
    for (sys_days d = lo; d <= hi; d += days{1}) {
        out.push_back(year_month_day{d});
    }
    return out;
}

}  // namespace

double pnl_per_price_unit_per_lot(const SymbolSpecs& specs) {
    // Python also checks a raw "point_value" CSV column before this chain,
    // but specs.csv never contains one in this dataset (see specs.csv
    // header) — trade_contract_size is always the first real fallback hit.
    if (specs.trade_contract_size > 0.0) {
        return specs.trade_contract_size;
    }
    if (specs.trade_tick_size > 0.0) {
        return specs.trade_tick_value / specs.trade_tick_size;
    }
    return 1.0;
}

const SymbolSpecs& load_symbol_specs(const std::string& symbol, bool use_cache) {
    auto& cache = specs_cache();
    if (use_cache) {
        if (auto it = cache.find(symbol); it != cache.end()) {
            return it->second;
        }
    }

    const auto paths = config::get_paths();
    if (paths.broker.empty()) {
        throw std::runtime_error(
            "config.json's paths.broker is not set -- specs_root is broker-subdivided "
            "(specs_root/<broker>/<symbol>/specs.csv), so a broker must be selected, e.g. \"IC Markets\".");
    }
    const fs::path file_path = fs::path(paths.specs_root) / paths.broker / symbol / "specs.csv";
    if (!fs::exists(file_path)) {
        std::string available;
        for (const auto& b : config::list_known_brokers(paths.specs_root)) available += (available.empty() ? "" : ", ") + b;
        if (!fs::is_directory(fs::path(paths.specs_root) / paths.broker)) {
            throw std::runtime_error("Broker '" + paths.broker + "' (config.json paths.broker) has no spec folder under " +
                                     paths.specs_root + ". Available brokers: " + (available.empty() ? "(none found)" : available));
        }
        throw std::runtime_error("Broker '" + paths.broker + "' has no specs for " + symbol + " -- missing file: " +
                                 file_path.string() + " (folder = our symbol name; the broker's own name for it goes in the mt5_symbol column)");
    }

    // Column order is pinned explicitly (rather than trusting CSV column
    // order) and cast to the intended type, so this doesn't silently break
    // if a future specs.csv reorders or adds columns.
    const std::string query = std::format(
        "SELECT CAST(symbol AS VARCHAR), CAST(mt5_symbol AS VARCHAR), CAST(point AS DOUBLE), "
        "CAST(trade_tick_size AS DOUBLE), CAST(trade_tick_value AS DOUBLE), CAST(digits AS INTEGER), "
        "CAST(spread AS DOUBLE), CAST(trade_contract_size AS DOUBLE), CAST(volume_min AS DOUBLE), "
        "CAST(volume_max AS DOUBLE), CAST(volume_step AS DOUBLE), CAST(swap_long AS DOUBLE), "
        "CAST(swap_short AS DOUBLE), CAST(swap_mode AS INTEGER), CAST(swap_rollover3days AS INTEGER), "
        "CAST(trade_mode AS INTEGER), CAST(filling_mode AS INTEGER), CAST(expiration_mode AS INTEGER), "
        "CAST(margin_initial AS DOUBLE), CAST(margin_maintenance AS DOUBLE), CAST(margin_hedged AS DOUBLE), "
        "CAST(margin_currency AS VARCHAR), CAST(currency_base AS VARCHAR), CAST(currency_profit AS VARCHAR) "
        "FROM '{}' LIMIT 1",
        file_path.generic_string());

    duckdb::Connection con(db_instance());
    auto result = con.Query(query);
    if (result->HasError()) {
        throw std::runtime_error("Failed to read specs file: " + file_path.string());
    }

    bool found_row = false;
    SymbolSpecs specs;
    for (auto& row : *result) {
        specs.symbol = row.GetValue<std::string>(0);
        specs.mt5_symbol = row.GetValue<std::string>(1);
        specs.point = row.GetValue<double>(2);
        specs.trade_tick_size = row.GetValue<double>(3);
        specs.trade_tick_value = row.GetValue<double>(4);
        specs.digits = row.GetValue<int>(5);
        specs.spread = row.GetValue<double>(6);
        specs.trade_contract_size = row.GetValue<double>(7);
        specs.volume_min = row.GetValue<double>(8);
        specs.volume_max = row.GetValue<double>(9);
        specs.volume_step = row.GetValue<double>(10);
        specs.swap_long = row.GetValue<double>(11);
        specs.swap_short = row.GetValue<double>(12);
        specs.swap_mode = row.GetValue<int>(13);
        specs.swap_rollover3days = row.GetValue<int>(14);
        specs.trade_mode = row.GetValue<int>(15);
        specs.filling_mode = row.GetValue<int>(16);
        specs.expiration_mode = row.GetValue<int>(17);
        specs.margin_initial = row.GetValue<double>(18);
        specs.margin_maintenance = row.GetValue<double>(19);
        specs.margin_hedged = row.GetValue<double>(20);
        specs.margin_currency = row.GetValue<std::string>(21);
        specs.currency_base = row.GetValue<std::string>(22);
        specs.currency_profit = row.GetValue<std::string>(23);
        found_row = true;
        break;  // LIMIT 1 in the query already guarantees at most one row.
    }

    if (!found_row) {
        throw std::runtime_error("Specs file has no rows: " + file_path.string());
    }
    specs.point_value = pnl_per_price_unit_per_lot(specs);

    auto [it, _] = cache.insert_or_assign(symbol, std::move(specs));
    return it->second;
}

void clear_specs_cache() { specs_cache().clear(); }

std::vector<Tick> get_day_ticks(const std::string& symbol,
                                 year_month_day day,
                                 std::optional<year_month_day> start_date,
                                 std::optional<year_month_day> end_date) {
    if (start_date && day < *start_date) {
        return {};
    }
    if (end_date && day > *end_date) {
        return {};
    }

    const auto [iso_year, iso_week] = iso_week_of(day);
    const auto& week_days = load_week(symbol, iso_year, iso_week);
    if (auto it = week_days.find(day); it != week_days.end()) {
        return it->second;
    }
    return {};
}

void clear_tick_cache() { week_tick_cache().clear(); }

void clear_caches() {
    clear_specs_cache();
    clear_tick_cache();
}

namespace {

// One unit of prefetch work: read this symbol's file for this ISO week.
struct MissingWeek {
    std::string symbol;
    int iso_year;
    unsigned iso_week;
};

// Every (symbol, ISO week) a request touches that isn't cached yet.
void collect_missing_weeks(const PrefetchRequest& request, std::vector<MissingWeek>& out) {
    std::set<std::pair<int, unsigned>> weeks;
    for (const auto& d : request.dates) {
        if (request.start_date && d < *request.start_date) continue;
        if (request.end_date && d > *request.end_date) continue;
        const auto [iso_year, iso_week] = iso_week_of(d);
        weeks.insert({iso_year, iso_week});
    }
    for (const auto& w : weeks) {
        if (!is_week_cached(request.symbol, w.first, w.second)) {
            out.push_back(MissingWeek{request.symbol, w.first, w.second});
        }
    }
}

// One work queue over the whole batch — workers pull the next week as soon as
// they're free, so neither a 35 MB straggler nor a symbol boundary stalls them.
void load_missing_weeks(const std::vector<MissingWeek>& missing, bool parallel) {
    if (missing.empty()) {
        return;
    }
    if (!parallel || missing.size() == 1) {
        for (const auto& w : missing) {
            load_week(w.symbol, w.iso_year, w.iso_week);
        }
        return;
    }

    const size_t worker_count = std::min(kMaxPrefetchWorkers, missing.size());
    std::atomic<size_t> next_index{0};
    std::vector<std::future<void>> workers;
    workers.reserve(worker_count);
    for (size_t i = 0; i < worker_count; ++i) {
        workers.push_back(std::async(std::launch::async, [&missing, &next_index] {
            for (;;) {
                const size_t j = next_index.fetch_add(1, std::memory_order_relaxed);
                if (j >= missing.size()) return;
                load_week(missing[j].symbol, missing[j].iso_year, missing[j].iso_week);
            }
        }));
    }
    for (auto& f : workers) {
        f.get();
    }
}

}  // namespace

void prefetch_ticks_for_symbols(const std::vector<PrefetchRequest>& requests, bool parallel) {
    std::vector<MissingWeek> missing;
    for (const auto& request : requests) {
        collect_missing_weeks(request, missing);
    }
    load_missing_weeks(missing, parallel);
}

void prefetch_ticks_for_dates(const std::string& symbol,
                               const std::vector<year_month_day>& dates,
                               std::optional<year_month_day> start_date,
                               std::optional<year_month_day> end_date,
                               bool parallel) {
    std::vector<MissingWeek> missing;
    collect_missing_weeks(PrefetchRequest{symbol, dates, start_date, end_date}, missing);
    load_missing_weeks(missing, parallel);
}


bool week_tick_file_exists(const std::string& symbol, year_month_day day) {
    const auto tick_root = config::get_paths().tick_root;
    const auto [iso_year, iso_week] = iso_week_of(day);
    return fs::exists(week_file_path(tick_root, symbol, iso_year, iso_week));
}

bool day_has_ticks(const std::string& symbol, year_month_day day) {
    if (!week_tick_file_exists(symbol, day)) {
        return false;
    }
    return !get_day_ticks(symbol, day).empty();
}

std::map<year_month_day, std::vector<Tick>> load_yearly_ticks_fast(
    const std::string& symbol,
    int year_val,
    std::optional<std::vector<year_month_day>> dates_needed,
    std::optional<year_month_day> start_date,
    std::optional<year_month_day> end_date) {
    const auto tick_root = config::get_paths().tick_root;
    if (!fs::exists(fs::path(tick_root) / symbol)) {
        return {};
    }

    std::vector<year_month_day> wanted;
    if (dates_needed) {
        for (const auto& d : *dates_needed) {
            if (start_date && d < *start_date) continue;
            if (end_date && d > *end_date) continue;
            wanted.push_back(d);
        }
    } else {
        wanted = enumerate_year_dates(year_val, start_date, end_date);
    }
    if (wanted.empty()) {
        return {};
    }

    prefetch_ticks_for_dates(symbol, wanted, start_date, end_date, /*parallel=*/true);

    std::map<year_month_day, std::vector<Tick>> result;
    for (const auto& d : wanted) {
        auto day_ticks = get_day_ticks(symbol, d, start_date, end_date);
        if (!day_ticks.empty()) {
            result[d] = std::move(day_ticks);
        }
    }
    return result;
}

}  // namespace core::data
