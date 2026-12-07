// CLI runner for the shared-account multi-symbol backtest — the C++
// equivalent of the old engine's backtest_multi_symbol.py.
//
// Symbols come from config.json's multi_asset.symbols, minus
// multi_asset.exclude_symbols (comma-separated, case-insensitive) — matches
// Python's forced_multi_asset_symbols(), minus the tick-data-availability
// filter (core/pipelines/run_context.py's available_symbols() scans the tick
// root directory listing, which isn't ported; a symbol with no tick data
// just produces zero trades here instead of being dropped up front).
//
// If config.json's walk_forward.enabled is true, each symbol gets its own
// core::pipelines::compute_date_split() — a symbol with too few signal days
// to split just runs full-history instead (matches Python's
// run_standard_portfolio() / _build_job() exactly: splits are computed
// per-symbol, and any symbol without a valid split falls back to unbounded).
// The in-sample portfolio run uses every symbol (bounded or not); the
// out-of-sample run only includes symbols that actually got a split.
//
// Output path matches Python's run_standard_portfolio() layout, nested under
// the strategy name (config.json's "strategy_name") same as 10_single_symbol_backtest_cli:
// {output_root}/{strategy_name}/standard/MULTI_BACKTEST/backtest/        (walk-forward disabled)
// {output_root}/{strategy_name}/standard/MULTI_BACKTEST/in_sample/        (walk-forward enabled)
// {output_root}/{strategy_name}/standard/MULTI_BACKTEST/out_of_sample/
//
// After each CSV write, automatically shells out to
// core/reporting/generate_charts.py for that phase (core::reporting::generate_charts)
// -- charts are not a separate manual step.
//
// The actual logic lives in core::pipelines::run_multi_backtest_now()
// (core/pipelines/multi_backtest_runner.h) -- extracted 2026-10-10 so
// core/pipelines/full_pipeline.cpp's multi-broker loop can call it directly,
// in-process, instead of spawning a fresh copy of this exe per broker (which
// would cold-start the tick cache every time; see that file's module
// comment). This main() is now just argument parsing + the one call.
#include "core/pipelines/multi_backtest_runner.h"
#include "core/platform/cli_args.h"
#include "core/platform/console.h"
#include "core/reporting/chart_trigger.h"

// argc/argv only for --no-charts; 03_multi_backtest_cli takes no positional arguments.
int main(int argc, char** argv) {
    core::platform::enable_utf8_console();
    core::reporting::set_charts_enabled(!core::platform::has_no_charts_flag(argc, argv));
    return core::pipelines::run_multi_backtest_now() ? 0 : 1;
}
