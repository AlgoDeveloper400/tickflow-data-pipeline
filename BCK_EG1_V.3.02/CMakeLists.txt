cmake_minimum_required(VERSION 3.20)
project(BacktestEngine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Every engine source, compiled exactly once into a static library (see
# backtest_engine_lib below) and shared by every executable target. Previously
# each add_executable() repeated this whole list and CMake compiled it fresh
# per target (6 targets = 6x the compilation for identical objects) -- that's
# why every change here used to mean a multi-minute rebuild. Add new engine
# .cpp files here; CLI-specific mains stay out of this list.
set(ENGINE_SOURCES
    core/config/config_loader.cpp
    core/config/run_identity.cpp
    core/platform/console.cpp
    core/platform/parallel_jobs.cpp
    core/data/data_loader.cpp
    core/data/iso_calendar.cpp
    core/data/table_writer.cpp
    core/data/price_lookup.cpp
    core/execution/commission.cpp
    core/execution/margin.cpp
    core/execution/numpy_rng.cpp
    core/execution/execution_quality.cpp
    core/execution/market_depth.cpp
    core/execution/order_settings.cpp
    core/execution/order_fills.cpp
    core/execution/lot_scaling.cpp
    core/metrics/metrics.cpp
    core/strategy/trade_limits.cpp
    core/strategy/coin_flip.cpp
    strategies/file_signals/signal_file_io.cpp
    strategies/file_signals/signal_provider.cpp
    core/strategy/active_strategy.cpp
    core/execution/iceberg_orders.cpp
    core/strategy/signal_file_exits.cpp
    core/simulation/simulator.cpp
    core/news/holiday_module.cpp
    core/news/news_module.cpp
    core/simulation/intraday_session.cpp
    core/simulation/portfolio_equity.cpp
    core/simulation/portfolio_sim.cpp
    core/simulation/engine.cpp
    core/reporting/trade_csv_writer.cpp
    core/reporting/chart_trigger.cpp
    core/pipelines/date_split.cpp
    core/pipelines/run_context.cpp
    core/rolling/rolling_windows.cpp
    core/rolling/rolling_output.cpp
    core/rolling/rolling_pipeline.cpp
    core/pipelines/full_pipeline.cpp
    core/pipelines/multi_backtest_runner.cpp
    core/sizing/cell_metrics.cpp
    core/sizing/sizing_sweep.cpp
    core/sizing/breakeven_trailing_sweep.cpp
    core/sizing/sizing_output.cpp
)

set(DUCKDB_DIR "${CMAKE_SOURCE_DIR}/third_party/duckdb")

add_library(backtest_engine_lib STATIC ${ENGINE_SOURCES})

# PUBLIC: propagates to every target that links backtest_engine_lib, so each
# CLI's own add_executable() doesn't need to repeat any of this.
target_include_directories(backtest_engine_lib PUBLIC
    "${CMAKE_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/third_party"
    "${DUCKDB_DIR}"
)
# So config_loader.cpp can find config.json (and chart_trigger.cpp can find
# scripts/generate_charts.py) regardless of the process's cwd.
target_compile_definitions(backtest_engine_lib PUBLIC PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")
target_link_libraries(backtest_engine_lib PUBLIC "${DUCKDB_DIR}/duckdb.lib")

function(configure_engine_target target_name)
    target_link_libraries(${target_name} PRIVATE backtest_engine_lib)

    # duckdb.dll must sit next to the .exe at runtime
    add_custom_command(TARGET ${target_name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${DUCKDB_DIR}/duckdb.dll"
            "$<TARGET_FILE_DIR:${target_name}>/duckdb.dll"
    )
endfunction()

# Regression-test suite (see tests/) — every ported module's
# verified-against-real-Python-output checks, not example/planning code.
# Every runnable CLI entry point (a thin main() calling into core/) lives
# under scripts/ instead, alongside the Python scripts they hand off to.
add_executable(regression_tests
    tests/main.cpp
    tests/metrics_test.cpp
    tests/coin_flip_test.cpp
    tests/intraday_session_test.cpp
    tests/backtest_test.cpp
    tests/portfolio_backtest_test.cpp
    tests/rolling_windows_test.cpp
    tests/strategy_signals_test.cpp
    tests/money_format_test.cpp
    tests/news_holiday_test.cpp
    tests/lot_scaling_test.cpp
    tests/run_identity_test.cpp
    tests/margin_test.cpp
)
configure_engine_target(regression_tests)

# Real CLI: run_backtest() for one symbol, write trades.csv/summary.csv, then
# automatically draw charts via scripts/generate_charts.py.
add_executable(10_single_symbol_backtest_cli scripts/10_single_symbol_backtest_cli.cpp)
configure_engine_target(10_single_symbol_backtest_cli)

# Real CLI: run_portfolio_backtest() for config.json's multi_asset.symbols,
# write trades.csv/summary.csv, then automatically draw charts.
add_executable(03_multi_backtest_cli scripts/03_multi_backtest_cli.cpp)
configure_engine_target(03_multi_backtest_cli)

# Real CLI: rolling-window backtest + walk-forward validation for one symbol.
add_executable(12_single_symbol_rolling_validation_cli scripts/12_single_symbol_rolling_validation_cli.cpp)
configure_engine_target(12_single_symbol_rolling_validation_cli)

# Real CLI: rolling-window backtest + walk-forward validation for config.json's
# multi_asset.symbols, shared account.
add_executable(04_multi_rolling_validation_cli scripts/04_multi_rolling_validation_cli.cpp)
configure_engine_target(04_multi_rolling_validation_cli)

# Real CLI: full standard-pipeline orchestrator -- runs multi backtest,
# rolling validation, portfolio Monte Carlo, coin-flip comparison, iceberg
# comparison and FTMO stages/payouts for one strategy, in dependency order,
# so they don't have to be invoked script-by-script by hand. Deliberately
# excludes the sizing-sweep tools below (external to this pipeline).
add_executable(01_full_pipeline_cli scripts/01_full_pipeline_cli.cpp)
configure_engine_target(01_full_pipeline_cli)

# Real CLI: same full pipeline as 01_full_pipeline_cli above, run for EVERY
# registered strategy in one go -- fully automatable across the whole
# strategy set instead of one invocation per strategy.
add_executable(02_full_pipeline_all_strategies_cli scripts/02_full_pipeline_all_strategies_cli.cpp)
configure_engine_target(02_full_pipeline_all_strategies_cli)

# Real CLI: stoploss/lot-size sizing sweep (margin safety, not profit) for
# one symbol.
add_executable(13_sizing_sweep_cli scripts/13_sizing_sweep_cli.cpp)
configure_engine_target(13_sizing_sweep_cli)

# Real CLI: sizing sweep run independently for every config.json
# multi_asset.symbols entry.
add_executable(14_multi_sizing_sweep_cli scripts/14_multi_sizing_sweep_cli.cpp)
configure_engine_target(14_multi_sizing_sweep_cli)
