// Shared infrastructure for running many independent full-backtest jobs
// (rolling-validation windows, sizing-sweep grid cells, ...) across several
// threads. Extracted from core/rolling/rolling_pipeline.cpp, which was the
// first caller — see that file for why the pre-warm step exists.
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace core::platform {

// Serialises progress lines from parallel workers so they don't interleave
// mid-line. Nothing else needs to run on the main thread.
void log_line(const std::string& line);

// Everything a parallel job reads from a process-wide cache, faulted in once
// on the calling thread before any worker starts.
//
// This is required, not an optimisation: the symbol-specs cache
// (core/data/data_loader.cpp) is documented single-threaded, the merged
// per-symbol strategy config cache in signal_provider.cpp is an unguarded
// unordered_map, and the shared news/holiday filters are lazily constructed
// with no lock. Concurrent first-touch of any of those is a data race. Once
// warmed, they are only read, and concurrent reads are safe. Any new caller
// of run_jobs_parallel must warm whatever process-wide caches its job
// function touches before dispatching.
void prewarm_shared_caches(const std::vector<std::string>& symbols);

// Runs job(i) for i in [0, count), on at most `cores` threads. Results go
// into caller-owned slots indexed by i, so output order never depends on
// completion order and a run is reproducible whatever the core count is.
void run_jobs_parallel(size_t count, int cores, const std::function<void(size_t)>& job);

}  // namespace core::platform
