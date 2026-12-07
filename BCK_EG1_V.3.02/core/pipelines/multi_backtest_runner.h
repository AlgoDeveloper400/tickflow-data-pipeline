// Extracted from scripts/03_multi_backtest_cli.cpp's main() so the exact
// same logic can be called repeatedly IN-PROCESS (core::pipelines::
// run_full_pipeline()'s multi-broker loop, added 2026-10-10) without paying
// a fresh process's cold tick-cache cost every time -- the CLI's own main()
// is now a thin wrapper around this. See core/pipelines/full_pipeline.h's
// module comment for why that matters for broker comparison specifically:
// tick data (core::data's week cache, keyed by symbol+year+week) is
// broker-independent and stays warm across repeated calls to this function
// within one process; only core::data::clear_specs_cache() needs calling
// between broker switches, by the caller, not this function.
#pragma once

namespace core::pipelines {

// Runs the shared-account multi-symbol backtest using WHATEVER config.json
// currently resolves to at call time (strategy_name, paths.broker,
// coin_flip_baseline.enabled, the active strategy's enable_iceberg -- every
// one of these determines the output folder suffix and/or the simulation
// itself, exactly as 03_multi_backtest_cli.exe already behaves). Writes
// trades/summary CSVs and (if core::reporting::charts_enabled()) charts,
// same as the CLI. Returns false only on a hard config error (no
// multi_asset.symbols configured after exclude_symbols) -- zero trades
// executed is not a failure, same as the CLI's own 0 exit code for that case.
bool run_multi_backtest_now();

}  // namespace core::pipelines
