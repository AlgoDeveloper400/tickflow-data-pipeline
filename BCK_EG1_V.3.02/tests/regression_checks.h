// The C++ engine's regression suite. Each function runs a real piece of the
// engine and returns the number of failed checks (0 = all passed).
//
// History: this suite originally pinned the engine to numbers captured from the
// old Python engine on the old market-order strategy and the old
// signal files. Once the strategies moved to stop orders with per-signal SL/TP
// and the signal files changed, those pinned numbers no longer described the
// engine (83 checks failed, none of them a real bug), so the suite was rebuilt
// (2026-09-21) around checks that cannot go stale and cannot pass by construction:
//   - hand-computed scenarios on synthetic ticks   (intraday_session_test.cpp)
//   - the Python reference implementation's values  (metrics_test.cpp)
//   - an independent re-derivation of the hash/plan (coin_flip_test.cpp, rolling_windows_test.cpp)
//   - properties + independent oracles on real data (backtest_test.cpp, portfolio_backtest_test.cpp)
//   - loaders vs an independent DuckDB read of each signal file (strategy_signals_test.cpp)
// tests/main.cpp (regression_tests.exe) runs them all.
#pragma once

int run_metrics_regression_check();
int run_coin_flip_regression_check();
int run_intraday_session_regression_check();
int run_backtest_regression_check();
int run_portfolio_backtest_regression_check();
int rolling_window_planning_regression_check();
int run_strategy_signals_regression_check();
int run_money_format_regression_check();
int run_news_holiday_regression_check();
int run_lot_scaling_regression_check();
int run_run_identity_regression_check();
int run_margin_regression_check();
