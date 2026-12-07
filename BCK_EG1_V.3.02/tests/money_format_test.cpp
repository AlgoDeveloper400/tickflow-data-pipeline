// Console money formatting (core/platform/money_format.h). Every expected string
// is written out by hand -- and deliberately mirrors tests_python/test_money_format.py
// case for case, so the C++ console and the Python charts can't drift apart.
//
// The regression that prompted all of this: `std::cout << 1095570.0` prints
// "1.09557e+06".
#include <limits>
#include <sstream>
#include <string>

#include "core/platform/money_format.h"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

int run_money_format_regression_check() {
    using namespace core::platform;
    testutil::Suite t("money_format", "console money formatting, K / M / B (core/platform/money_format.h)");

    // The number that started this -- prove the default stream really is the problem, then the fix.
    std::ostringstream raw;
    raw << 1095570.0;
    t.eq(raw.str(), std::string("1.09557e+06"), "default stream formatting IS scientific (the bug being avoided)");
    t.eq(money(1095570.12), std::string("$1,095,570.12 ($1.10M)"), "the reported balance, readable");
    t.eq(with_commas(1095570.123), std::string("1,095,570.12"), "comma grouping");

    // Each unit boundary.
    t.eq(abbrev_money(950.0), std::string("$950"), "below 1K: plain whole number");
    t.eq(abbrev_money(950.5), std::string("$950.50"), "below 1K keeps cents");
    t.eq(abbrev_money(1000.0), std::string("$1.00K"), "exactly 1K");
    t.eq(abbrev_money(12500.0), std::string("$12.50K"), "12.5K");
    t.eq(abbrev_money(214350.0), std::string("$214.35K"), "214.35K");
    t.eq(abbrev_money(1e6), std::string("$1.00M"), "exactly 1M");
    t.eq(abbrev_money(2.35e9), std::string("$2.35B"), "billions");
    t.eq(abbrev_money(4.2e12), std::string("$4.20T"), "trillions");

    // Rounding overflow rolls UP a unit -- never "$1000.00K".
    t.eq(abbrev_money(999999.5), std::string("$1.00M"), "999,999.5 -> 1.00M");
    t.eq(abbrev_money(999999999.0), std::string("$1.00B"), "999,999,999 -> 1.00B");
    t.eq(abbrev_money(999.999), std::string("$1.00K"), "999.999 -> 1.00K");

    // Negatives keep the sign in front of the symbol; no "-0.00".
    t.eq(abbrev_money(-1095570.0), std::string("-$1.10M"), "negative millions");
    t.eq(money(-1234.5), std::string("-$1,234.50 (-$1.23K)"), "negative money()");
    t.eq(money(-0.001), std::string("$0.00"), "a sub-cent negative prints $0.00, never -$0.00");
    t.eq(money(950.25), std::string("$950.25"), "small amounts get no abbreviation suffix");

    // Non-finite values never crash a print.
    t.eq(abbrev_money(std::numeric_limits<double>::quiet_NaN()), std::string("n/a"), "NaN");
    t.eq(abbrev_money(std::numeric_limits<double>::infinity()), std::string("$inf"), "+inf");
    t.eq(abbrev_money(-std::numeric_limits<double>::infinity()), std::string("-$inf"), "-inf");

    return t.finish();
}
