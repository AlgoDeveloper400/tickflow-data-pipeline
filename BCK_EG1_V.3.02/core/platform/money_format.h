// Human-readable money for console output -- the C++ twin of
// core/reporting/money_format.py (same K / M / B rules, so the terminal and the
// charts read identically).
//
// Why: a bare `std::cout << capital` uses default stream formatting (6
// significant digits), which flips to scientific notation once a value passes
// 1,000,000 -- a $1,095,570 balance prints as "1.09557e+06". Accounts here are
// heading into the millions, so every console money value goes through this.
//
// Header-only; nothing to link.
#pragma once

#include <cmath>
#include <cstdio>
#include <string>

namespace core::platform {

// 1234567.891 -> "1,234,567.89" (sign kept, never scientific notation).
inline std::string with_commas(double value, int decimals = 2) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", decimals, std::fabs(value));
    std::string s = buf;
    const size_t dot = s.find('.');
    const int int_end = static_cast<int>(dot == std::string::npos ? s.size() : dot);
    for (int i = int_end - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
    // No "-0.00": only show the sign if something non-zero survives the rounding.
    const bool all_zero = s.find_first_not_of("0.,") == std::string::npos;
    return (value < 0.0 && !all_zero ? "-" : "") + s;
}

// 950 -> "$950", 12500 -> "$12.50K", 1095570 -> "$1.10M", 2.35e9 -> "$2.35B".
// Rounding that would print "1000.00K" rolls up to "$1.00M" instead.
inline std::string abbrev_money(double value, int decimals = 2) {
    if (std::isnan(value)) return "n/a";
    if (std::isinf(value)) return value < 0 ? "-$inf" : "$inf";

    static const struct { double unit; char suffix; } kUnits[] = {
        {1e12, 'T'}, {1e9, 'B'}, {1e6, 'M'}, {1e3, 'K'}};
    const std::string sign = value < 0.0 ? "-" : "";
    const double mag = std::fabs(value);

    auto fmt = [&](double scaled) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.*f", decimals, scaled);
        return std::string(buf);
    };

    for (int i = 0; i < 4; ++i) {
        if (mag >= kUnits[i].unit) {
            double unit = kUnits[i].unit;
            char suffix = kUnits[i].suffix;
            std::string text = fmt(mag / unit);
            if (std::stod(text) >= 1000.0 && i > 0) {  // roll UP a unit, never "1000.00K"
                unit = kUnits[i - 1].unit;
                suffix = kUnits[i - 1].suffix;
                text = fmt(mag / unit);
            }
            return sign + "$" + text + suffix;
        }
    }
    std::string text = (mag == std::floor(mag)) ? std::to_string(static_cast<long long>(mag)) : fmt(mag);
    if (std::stod(text) >= 1000.0) return sign + "$" + fmt(mag / 1e3) + "K";  // 999.999 -> "$1.00K"
    return sign + "$" + text;
}

// What the console prints for a money amount: the exact figure with commas, plus
// the abbreviation once it's big enough to be worth one --
//   money(950.25)     -> "$950.25"
//   money(1095570.12) -> "$1,095,570.12 ($1.10M)"
inline std::string money(double value) {
    const std::string num = with_commas(value, 2);  // "-1,234.50" or "1,234.50" (no "-0.00")
    const std::string full = (num[0] == '-') ? "-$" + num.substr(1) : "$" + num;
    if (std::fabs(value) >= 1000.0) return full + " (" + abbrev_money(value) + ")";
    return full;
}

}  // namespace core::platform
