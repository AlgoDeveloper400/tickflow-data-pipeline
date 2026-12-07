// Runs every regression check in this suite (see regression_checks.h and each
// check's own .cpp file for exactly what it verifies and where its expected
// values come from) and reports a combined pass/fail. This is
// regression_tests.exe -- the project's accumulated correctness proof.
#include <iostream>

#include "tests/regression_checks.h"
#include "core/platform/console.h"

int main() {
    core::platform::enable_utf8_console();
    int failures = 0;
    failures += run_metrics_regression_check();
    failures += run_coin_flip_regression_check();
    failures += run_intraday_session_regression_check();
    failures += rolling_window_planning_regression_check();
    failures += run_backtest_regression_check();
    failures += run_portfolio_backtest_regression_check();
    failures += run_strategy_signals_regression_check();
    failures += run_money_format_regression_check();
    failures += run_news_holiday_regression_check();
    failures += run_lot_scaling_regression_check();
    failures += run_run_identity_regression_check();
    failures += run_margin_regression_check();

    if (failures == 0) {
        std::cout << "\nAll checks passed (all suites)." << std::endl;
    } else {
        std::cout << "\n" << failures << " check(s) FAILED (all suites)." << std::endl;
        return 1;
    }
    return 0;
}
