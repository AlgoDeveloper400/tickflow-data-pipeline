// Account-growth lot scaling: as the account's peak equity climbs above
// initial capital, scale every trade's lot size up by a step; when equity
// pulls back into a drawdown from that peak, drop straight back to the base
// (1x) lot size until it recovers. Toggled and tuned in root config.json's
// "lot_scaling" section -- off by default, applies engine-wide across every
// strategy when on (not a per-strategy setting).
#pragma once

#include "nlohmann/json.hpp"

namespace core::execution {

struct LotScalingSettings {
    bool enabled = false;
    // PERCENT-based steps (the way to scale, changed 2026-10-23): every this
    // many percent of ACCOUNT GROWTH -- peak profit as a % of initial capital --
    // adds one more scale_increase_pct step. 10 = every +10% the account grows.
    // Because it is relative to the account, it means the same thing on a $10K
    // account and a $1M one. 0 (the default) = not set, fall back to the legacy
    // dollar step below.
    double scale_step_pct = 0.0;
    // LEGACY dollar step, used only when scale_step_pct is 0/absent: every this
    // many dollars of PEAK profit (peak_capital - initial_capital) adds one step.
    double scale_step_usd = 1000.0;
    // % lot-size increase per step, applied cumulatively (2 steps = 2x this).
    double scale_increase_pct = 10.0;
    // Pullback rule. PERCENT mode: once equity is this many POINTS of growth
    // (on initial capital) or more below its peak -- e.g. 10 = peak +50% pulled
    // back to +40% -- the lot level follows the account's CURRENT growth down the
    // same step ladder (so +40% gets the +40% lot, not base); base lots only when
    // current growth is below one step. Within the band, the peak's level holds;
    // recovering into it brings the peak's level back. 0 = never step down.
    // LEGACY dollar mode: drop straight to base once current capital is this many
    // percent below peak_capital (unchanged).
    double drawdown_reset_pct = 10.0;
};

LotScalingSettings get_lot_scaling_settings(const nlohmann::json& lot_scaling_cfg);

// The multiplier to apply to a signal's configured base lot_size for the
// NEXT trade, given the account's initial capital, its peak-ever capital so
// far, and its current capital. Pure function of those three numbers --
// callers own tracking peak_capital themselves (same running high-water mark
// engine.cpp/portfolio_sim.cpp already keep for max_drawdown_stop).
//
// Returns 1.0 (no scaling) when: disabled, initial_capital <= 0, no usable
// step size, or growth hasn't reached one full step yet.
// Otherwise 1.0 + steps * (scale_increase_pct / 100), where (percent mode)
//   steps = floor(peak growth % / scale_step_pct)        normally, but
//   steps = floor(CURRENT growth % / scale_step_pct)     (floored at 0) once equity is
//                                                        drawdown_reset_pct points or more below peak.
// Growth % = (capital - initial_capital) / initial_capital * 100.
// Legacy dollar mode (scale_step_pct == 0): steps = floor(peak profit $ / scale_step_usd),
// and a pullback of drawdown_reset_pct (of peak equity) drops straight to 1.0.
// The peak is a ratchet that never decreases, so a pullback pauses or steps down scaling
// without erasing the peak.
double lot_scaling_multiplier(const LotScalingSettings& settings, double initial_capital, double peak_capital,
                               double current_capital);

}  // namespace core::execution
