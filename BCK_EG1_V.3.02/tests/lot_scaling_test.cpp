// Lot scaling (core/execution/lot_scaling.h): the multiplier applied to every trade's base lot size as
// the account grows. Pure function of (initial, peak, current capital) + settings, so every expected
// number below is worked out by hand:
//   percent mode: steps = floor(peak growth % / scale_step_pct); multiplier = 1 + steps * increase% / 100
//   growth % = (peak - initial) / initial * 100  -- on a 200,000 account, +10% = +20,000
//   pullback (percent mode): once growth is `reset` points or more below the peak's growth, the level follows
//   CURRENT growth down the same ladder (peak +50% pulled back to +40% -> the +40% lot = 1.4x), floored at 1.0x;
//   within the band the peak's level holds. Points are on the starting capital (200,000 -> 10 points = 20,000).
#include "core/execution/lot_scaling.h"
#include "nlohmann/json.hpp"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

int run_lot_scaling_regression_check() {
    using core::execution::LotScalingSettings;
    using core::execution::get_lot_scaling_settings;
    using core::execution::lot_scaling_multiplier;
    testutil::Suite t("lot_scaling", "account-growth lot scaling, percent steps + legacy dollar steps (core/execution)");
    constexpr double tol = 1e-12;
    constexpr double kInitial = 200000.0;

    LotScalingSettings s;
    s.enabled = true;
    s.scale_step_pct = 10.0;      // every +10% of account growth ...
    s.scale_increase_pct = 10.0;  // ... adds +10% to the lot size
    s.drawdown_reset_pct = 10.0;

    // ---- percent steps, no drawdown (current == peak) ----
    auto m = [&](double peak, double current) { return lot_scaling_multiplier(s, kInitial, peak, current); };
    t.near(m(200000, 200000), 1.0, tol, "no growth -> 1.0x");
    t.near(m(190000, 190000), 1.0, tol, "below start -> 1.0x");
    t.near(m(219999, 219999), 1.0, tol, "+9.9995% is not a full step -> 1.0x");
    t.near(m(220000, 220000), 1.1, tol, "exactly +10% -> one step -> 1.1x (boundary not lost to float rounding)");
    t.near(m(239999, 239999), 1.1, tol, "+19.9995% -> still one step");
    t.near(m(240000, 240000), 1.2, tol, "exactly +20% -> 1.2x");
    t.near(m(258000, 258000), 1.2, tol, "+29% -> two steps -> 1.2x");
    t.near(m(260000, 260000), 1.3, tol, "exactly +30% -> 1.3x (29 vs 30 float trap)");
    t.near(m(440000, 440000), 2.2, tol, "+120% -> 12 steps -> 2.2x (lots track the account, not 25x as the $1,000 step gave)");
    t.near(m(700000, 700000), 3.5, tol, "+250% -> 25 steps -> 3.5x");

    // The point of percent steps: the multiplier is independent of account size.
    t.near(lot_scaling_multiplier(s, 10000.0, 12000.0, 12000.0), 1.2, tol, "same +20% on a 10,000 account -> 1.2x");
    t.near(lot_scaling_multiplier(s, 1000000.0, 1200000.0, 1200000.0), 1.2, tol, "same +20% on a 1,000,000 account -> 1.2x");

    // ---- pullback: follow the account down the ladder, base only below one step ----
    // peak 300,000 = +50% = 5 steps = 1.5x; reset band = 10 points = 20,000 of equity.
    t.near(m(300000, 300000), 1.5, tol, "at the peak -> 1.5x");
    t.near(m(300000, 290000), 1.5, tol, "pullback of 5 points (to +45%) is inside the band -> peak's 1.5x holds");
    t.near(m(300000, 281000), 1.5, tol, "pullback of 9.5 points -> still the peak's 1.5x");
    t.near(m(300000, 280000), 1.4, tol, "pullback of exactly 10 points (+50% -> +40%) -> the +40% lot, 1.4x -- not base");
    t.near(m(300000, 279999), 1.3, tol, "a hair deeper (+39.9995%) -> 3 steps -> 1.3x");
    t.near(m(300000, 260000), 1.3, tol, "+30% -> 1.3x");
    t.near(m(300000, 240000), 1.2, tol, "+20% -> 1.2x");
    t.near(m(300000, 220000), 1.1, tol, "+10% -> 1.1x (the lowest scaled level)");
    t.near(m(300000, 215000), 1.0, tol, "+7.5% is below one step -> base");
    t.near(m(300000, 200000), 1.0, tol, "back at the starting capital -> base");
    t.near(m(300000, 150000), 1.0, tol, "BELOW the starting capital -> base, never smaller (baseline is the floor)");
    t.near(m(300000, 285000), 1.5, tol, "recovering to +42.5% (7.5 points under the peak) -> the peak's 1.5x is back");
    // a higher peak: 330,000 = +65% = 6 steps = 1.6x
    t.near(m(330000, 330000), 1.6, tol, "new peak +65% (6 steps) -> 1.6x");
    t.near(m(330000, 320000), 1.6, tol, "5-point pullback to +60% -> the peak's 1.6x holds");
    t.near(m(330000, 310000), 1.5, tol, "10-point pullback to +55% -> follows current: 5 steps -> 1.5x");
    s.drawdown_reset_pct = 0.0;
    t.near(m(300000, 100000), 1.5, tol, "pullback rule off (0) -> the peak's level always holds");
    s.drawdown_reset_pct = 10.0;
    // percent steps mean the same on any account size
    t.near(lot_scaling_multiplier(s, 10000.0, 15000.0, 14000.0), 1.4, tol, "10,000 account: +50% peak, +40% now -> 1.4x");

    // ---- increase smaller than the step: lots grow slower than the account ----
    s.scale_increase_pct = 5.0;
    t.near(m(300000, 300000), 1.25, tol, "+50% = 5 steps x 5% -> 1.25x");
    s.scale_increase_pct = 10.0;

    // ---- off switches ----
    s.enabled = false;
    t.near(m(300000, 300000), 1.0, tol, "disabled -> 1.0x");
    s.enabled = true;
    t.near(lot_scaling_multiplier(s, 0.0, 300000, 300000), 1.0, tol, "initial capital 0 -> 1.0x (no divide)");

    // ---- legacy dollar step still works when no percent step is set ----
    LotScalingSettings legacy;
    legacy.enabled = true;
    legacy.scale_step_pct = 0.0;
    legacy.scale_step_usd = 1000.0;
    legacy.scale_increase_pct = 10.0;
    legacy.drawdown_reset_pct = 10.0;
    t.near(lot_scaling_multiplier(legacy, kInitial, 203500, 203500), 1.3, tol, "legacy $1,000 step: +3,500 -> 3 steps -> 1.3x");
    // legacy pullback is unchanged: below 90% of PEAK equity -> straight to base; at/above it -> the peak's level
    t.near(lot_scaling_multiplier(legacy, kInitial, 300000, 269999), 1.0, tol, "legacy: just below 90% of peak -> base");
    t.near(lot_scaling_multiplier(legacy, kInitial, 300000, 270000), 11.0, tol, "legacy: exactly 90% of peak -> peak's level (100 steps -> 11x)");
    legacy.scale_step_usd = 0.0;
    t.near(lot_scaling_multiplier(legacy, kInitial, 300000, 300000), 1.0, tol, "no step at all (0%, $0) -> 1.0x");

    // ---- a percent step takes priority over a dollar step when both are present ----
    LotScalingSettings both = s;
    both.scale_step_usd = 1000.0;
    t.near(lot_scaling_multiplier(both, kInitial, 220000, 220000), 1.1, tol, "both set -> percent wins (+10% = one step, not twenty)");

    // ---- parsing the config section ----
    const auto parsed = get_lot_scaling_settings(nlohmann::json{{"enabled", true}, {"scale_step_pct", 7.5},
                                                                 {"scale_increase_pct", 4.0}, {"drawdown_reset_pct", 12.0}});
    t.check(parsed.enabled, "parsed: enabled");
    t.near(parsed.scale_step_pct, 7.5, tol, "parsed: scale_step_pct");
    t.near(parsed.scale_increase_pct, 4.0, tol, "parsed: scale_increase_pct");
    t.near(parsed.drawdown_reset_pct, 12.0, tol, "parsed: drawdown_reset_pct");
    const auto defaults = get_lot_scaling_settings(nlohmann::json::object());
    t.check(!defaults.enabled && defaults.scale_step_pct == 0.0, "an empty section is disabled, percent step unset");
    // 7.5% steps on 200,000 -> 15,000 per step: +45,000 = 3 steps x 4% = 1.12x
    t.near(lot_scaling_multiplier(parsed, kInitial, 245000, 245000), 1.12, tol, "parsed settings drive the formula: 3 steps x 4% -> 1.12x");

    return t.finish();
}
