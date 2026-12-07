#include "core/platform/parallel_jobs.h"

#include <algorithm>
#include <atomic>
#include <future>
#include <iostream>
#include <mutex>

#include "core/config/config_loader.h"
#include "core/data/data_loader.h"
#include "core/news/holiday_module.h"
#include "core/news/news_module.h"
#include "core/strategy/active_strategy.h"

namespace core::platform {

namespace {
std::mutex& log_mutex() {
    static std::mutex m;
    return m;
}
}  // namespace

void log_line(const std::string& line) {
    std::scoped_lock guard(log_mutex());
    std::cout << line << std::flush;
}

void prewarm_shared_caches(const std::vector<std::string>& symbols) {
    core::config::get_trading_params();
    core::news::get_shared_news_filter();
    core::news::get_shared_holiday_filter();
    for (const auto& sym : symbols) {
        core::data::load_symbol_specs(sym);
        core::strategy::symbol_trading_cfg(sym);
    }
}

void run_jobs_parallel(size_t count, int cores, const std::function<void(size_t)>& job) {
    const size_t workers = std::min<size_t>(std::max(1, cores), count);
    if (workers <= 1) {
        for (size_t i = 0; i < count; ++i) job(i);
        return;
    }

    std::atomic<size_t> next_index{0};
    std::vector<std::future<void>> pool;
    pool.reserve(workers);
    for (size_t w = 0; w < workers; ++w) {
        pool.push_back(std::async(std::launch::async, [&next_index, count, &job] {
            for (;;) {
                const size_t i = next_index.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) return;
                job(i);
            }
        }));
    }
    for (auto& f : pool) f.get();
}

}  // namespace core::platform
