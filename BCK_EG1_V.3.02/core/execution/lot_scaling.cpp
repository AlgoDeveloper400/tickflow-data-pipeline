#include "core/execution/lot_scaling.h"

#include <algorithm>
#include <cmath>

namespace core::execution {

LotScalingSettings get_lot_scaling_settings(const nlohmann::json& lot_scaling_cfg) {
    LotScalingSettings settings;
    settings.enabled = lot_scaling_cfg.value("enabled", settings.enabled);
    settings.scale_step_pct = lot_scaling_cfg.value("scale_step_pct", settings.scale_step_pct);
    settings.scale_step_usd = lot_scaling_cfg.value("scale_step_usd", settings.scale_step_usd);
    settings.scale_increase_pct = lot_scaling_cfg.value("scale_increase_pct", settings.scale_increase_pct);
    settings.drawdown_reset_pct = lot_scaling_cfg.value("drawdown_reset_pct", settings.drawdown_reset_pct);
    return settings;
}

double lot_scaling_multiplier(const LotScalingSettings& settings, double initial_capital, double peak_capital,
                               double current_capital) {
    // Percent steps win when set; otherwise the legacy dollar step.
    const bool percent_mode = settings.scale_step_pct > 0.0;
    if (!settings.enabled || initial_capital <= 0.0 || (!percent_mode && settings.scale_step_usd <= 0.0)) {
        return 1.0;
    }

    const double peak_profit = peak_capital - initial_capital;

    if (!percent_mode) {
        // LEGACY dollar mode, unchanged: a pullback of drawdown_reset_pct (of PEAK equity) drops straight to base.
        if (settings.drawdown_reset_pct > 0.0 && peak_capital > 0.0) {
            const double drawdown_threshold = peak_capital * (1.0 - settings.drawdown_reset_pct / 100.0);
            if (current_capital < drawdown_threshold) {
                return 1.0;
            }
        }
        if (peak_profit <= 0.0) {
            return 1.0;
        }
        const int legacy_steps = static_cast<int>(std::floor(peak_profit / settings.scale_step_usd + 1e-9));
        return 1.0 + static_cast<double>(legacy_steps) * (settings.scale_increase_pct / 100.0);
    }

    // PERCENT mode. Everything is in points of growth on the STARTING capital (so +50% means equity is
    // 1.5x initial_capital). The lot level normally follows the PEAK growth (a ratchet), but once equity has
    // pulled back drawdown_reset_pct points or more below that peak, the level follows where the account is
    // NOW instead -- it steps down the same ladder it climbed (peak +50% -> pullback to +40% gives the +40%
    // lot), never straight to base. It reaches base (1.0x) only when current growth is below one step, which
    // includes any time equity is below the starting capital. Recovering to within the band of the old peak
    // brings the peak's level back.
    const double peak_pts = peak_profit / initial_capital * 100.0;
    if (peak_pts <= 0.0) {
        return 1.0;
    }
    double basis_pts = peak_pts;
    if (settings.drawdown_reset_pct > 0.0) {
        const double current_pts = (current_capital - initial_capital) / initial_capital * 100.0;
        // epsilon: a pullback of exactly drawdown_reset_pct counts (50% -> 40% steps down), not a hair short
        if (peak_pts - current_pts + 1e-9 >= settings.drawdown_reset_pct) {
            basis_pts = std::max(0.0, current_pts);
        }
    }
    const int steps = static_cast<int>(std::floor(basis_pts / settings.scale_step_pct + 1e-9));
    return 1.0 + static_cast<double>(steps) * (settings.scale_increase_pct / 100.0);
}

}  // namespace core::execution
