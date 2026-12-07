#include "core/execution/margin.h"

#include <algorithm>
#include <cmath>

namespace core::execution {

using core::data::SymbolSpecs;

double margin_per_lot(const SymbolSpecs& specs, double leverage, double entry_price) {
    leverage = std::max(1.0, leverage);
    const double margin_initial = specs.margin_initial;
    if (margin_initial <= 0.0) {
        return 0.0;
    }
    // margin_initial is the initial margin for 1 lot in UNITS OF THE BASE ASSET, the way MT5 reports it (IC Markets
    // gold/WTI: 100 = 100 oz / barrels, forex: 100000 units of the base currency) -- not dollars. In USD it is
    // units x price, so gold at 2000 -> 100 x 2000 / leverage; the same real margin the notional-based path gives.
    // When the base currency IS the account currency (USDJPY, USDZAR base USD) the units are already dollars. With
    // no price to convert by (entry_price <= 0) or no base currency known, the value is used as dollars, as before.
    const bool needs_price = entry_price > 0.0 && !specs.currency_base.empty() && specs.currency_base != "USD";
    return margin_initial * (needs_price ? entry_price : 1.0) / leverage;
}

double margin_for_position(const SymbolSpecs& specs,
                            double lot_size,
                            double entry_price,
                            double leverage,
                            bool portfolio_book) {
    const double mpl = margin_per_lot(specs, leverage, entry_price);
    if (mpl > 0.0) {
        return lot_size * mpl;
    }
    if (portfolio_book) {
        const double pv = specs.point_value;
        const double lev = std::max(1.0, leverage);
        if (entry_price > 0.0 && pv > 0.0) {
            return lot_size * entry_price * pv / lev;
        }
    }
    return 0.0;
}

double round_volume(double size, double step) {
    if (step <= 0.0) {
        return size;
    }
    return std::floor(size / step) * step;
}

double normalize_volume(double size, double min_volume, double max_volume, double volume_step) {
    if (size <= 0.0) {
        return 0.0;
    }
    if (volume_step > 0.0) {
        size = round_volume(size, volume_step);
    }
    if (max_volume > 0.0) {
        size = std::min(size, max_volume);
    }
    return std::max(min_volume, size);
}

std::pair<double, double> scale_lots_to_available_margin(const SymbolSpecs& specs,
                                                           double requested_lots,
                                                           double available_margin,
                                                           double leverage,
                                                           double entry_price,
                                                           bool portfolio_book) {
    if (requested_lots <= 0.0) {
        return {0.0, 0.0};
    }

    const double needed = margin_for_position(specs, requested_lots, entry_price, leverage, portfolio_book);
    if (needed <= 0.0) {
        return {requested_lots, 0.0};
    }

    const double mpl = needed / requested_lots;
    if (available_margin >= needed) {
        return {requested_lots, needed};
    }

    const double affordable = std::max(0.0, (available_margin / mpl) - specs.volume_step);
    const double filled = normalize_volume(affordable, specs.volume_min, specs.volume_max, specs.volume_step);
    if (filled < specs.volume_min) {
        return {0.0, 0.0};
    }
    return {filled, margin_for_position(specs, filled, entry_price, leverage, portfolio_book)};
}

}  // namespace core::execution
