// Margin per lot (core/execution/margin.h), the part that decides how much margin a broker's specs require.
// margin_initial in a specs.csv is in UNITS OF THE BASE ASSET (MT5 style), not dollars -- IC Markets gold/WTI report
// 100 (= 100 oz / barrels, the contract size), IC Markets forex 100000 -- so the USD margin per lot is
// margin_initial x price / leverage, except when the base currency already is USD. 0 means "no broker margin":
// the shared portfolio book then falls back to notional / leverage. Every expected number is worked out by hand:
//   gold at 2000, 100 oz, leverage 10      -> 100 x 2000 / 10        = 20,000 per lot
//   EURUSD at 1.08, 100000 EUR, leverage 10 -> 100000 x 1.08 / 10     = 10,800 per lot
//   USDJPY at 150, base USD, leverage 10    -> 100000 / 10            = 10,000 per lot (price must NOT be applied)
#include "core/data/data_loader.h"
#include "core/execution/margin.h"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

namespace {

core::data::SymbolSpecs specs_of(const char* base, double margin_initial, double contract = 100.0) {
    core::data::SymbolSpecs s;
    s.symbol = "T";
    s.currency_base = base;
    s.margin_initial = margin_initial;
    s.trade_contract_size = contract;
    s.point_value = contract;  // USD P&L per 1.0 price move per lot
    s.volume_min = 0.01;
    s.volume_step = 0.01;
    s.volume_max = 1000.0;
    return s;
}

}  // namespace

int run_margin_regression_check() {
    using namespace core::execution;
    testutil::Suite t("margin", "broker margin: margin_initial in asset units -> USD margin per lot (core/execution)");
    constexpr double tol = 1e-9;

    // ---- units of the asset x price / leverage ----
    const auto gold = specs_of("XAU", 100.0);
    t.near(margin_per_lot(gold, 10.0, 2000.0), 20000.0, tol, "gold: 100 oz x 2000 / 10 = 20,000 per lot");
    t.near(margin_per_lot(gold, 10.0, 4000.0), 40000.0, tol, "gold: scales with the price (4000 -> 40,000)");
    t.near(margin_per_lot(gold, 20.0, 2000.0), 10000.0, tol, "double the leverage halves the margin");
    t.near(margin_per_lot(gold, 0.2, 2000.0), 200000.0, tol, "leverage below 1 is treated as 1 (no leverage)");
    t.near(margin_for_position(gold, 5.0, 2000.0, 10.0), 100000.0, tol, "5 lots of gold = 100,000");

    const auto wti = specs_of("XTI", 100.0);
    t.near(margin_per_lot(wti, 10.0, 70.0), 700.0, tol, "WTI: 100 barrels x 70 / 10 = 700 per lot");

    const auto eurusd = specs_of("EUR", 100000.0, 100000.0);
    t.near(margin_per_lot(eurusd, 10.0, 1.08), 10800.0, tol, "EURUSD: 100000 x 1.08 / 10 = 10,800 per lot");

    // ---- base currency already USD: the units are dollars, the price must not be applied ----
    const auto usdjpy = specs_of("USD", 100000.0, 100000.0);
    t.near(margin_per_lot(usdjpy, 10.0, 150.0), 10000.0, tol, "USDJPY (base USD): 100000 / 10 = 10,000 per lot, price not applied");

    // ---- no price / no base currency: the value is used as dollars, exactly as before this change ----
    t.near(margin_per_lot(gold, 10.0, 0.0), 10.0, tol, "no entry price known: margin_initial / leverage (legacy dollars)");
    t.near(margin_per_lot(specs_of("", 100.0), 10.0, 2000.0), 10.0, tol, "no base currency known: legacy dollars");

    // ---- margin_initial 0 (Dukascopy, indices, BTC on every broker): unchanged ----
    const auto duka_gold = specs_of("XAU", 0.0);
    t.near(margin_per_lot(duka_gold, 10.0, 2000.0), 0.0, tol, "margin_initial 0 -> no broker margin per lot");
    t.near(margin_for_position(duka_gold, 1.0, 2000.0, 10.0, /*portfolio_book=*/false), 0.0, tol,
           "margin_initial 0, single-symbol simulator: no margin logic");
    t.near(margin_for_position(duka_gold, 1.0, 2000.0, 10.0, /*portfolio_book=*/true), 20000.0, tol,
           "margin_initial 0, portfolio book: notional 1 lot x 2000 x 100 / 10 = 20,000 -- same as the unit rule above");

    // ---- the two paths agree for gold: broker margin_initial (units) == notional / leverage ----
    t.near(margin_for_position(gold, 3.0, 2750.0, 10.0, true), margin_for_position(duka_gold, 3.0, 2750.0, 10.0, true), 1e-6,
           "IC Markets gold (units rule) equals the notional-based margin Dukascopy/FTMO use");

    // ---- fitting lots into the available margin ----
    {
        const auto [full, used] = scale_lots_to_available_margin(gold, 10.0, 250000.0, 10.0, 2000.0, true);
        t.near(full, 10.0, tol, "enough margin (250,000 vs 200,000 needed): all 10 lots");
        t.near(used, 200000.0, tol, "... using 200,000");
        const auto [part, used2] = scale_lots_to_available_margin(gold, 10.0, 50000.0, 10.0, 2000.0, true);
        // affordable = 50,000 / 20,000 - volume_step(0.01) = 2.49
        t.near(part, 2.49, tol, "only 50,000 available: 2.5 lots minus one volume step = 2.49 lots");
        t.near(used2, 2.49 * 20000.0, 1e-6, "... using 49,800");
        const auto [none, used3] = scale_lots_to_available_margin(gold, 10.0, 100.0, 10.0, 2000.0, true);
        t.near(none, 0.0, tol, "100 of margin available: below the minimum lot -> no trade");
        t.near(used3, 0.0, tol, "... and no margin used");
    }

    return t.finish();
}
