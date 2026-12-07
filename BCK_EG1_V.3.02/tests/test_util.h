// Small shared assertion helper for the regression suites. Every check is
// counted; a failing check prints what was expected vs. what was produced.
// A suite ends with finish(), which returns the number of failed checks (so
// tests/main.cpp can sum them) and prints "N checks passed" -- a suite that
// ran zero checks is itself reported as a failure, so a test that silently
// stops asserting can't look like a pass.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>

namespace testutil {

inline std::chrono::year_month_day ymd(int y, int m, int d) {
    return std::chrono::year_month_day{std::chrono::year{y}, std::chrono::month{static_cast<unsigned>(m)},
                                        std::chrono::day{static_cast<unsigned>(d)}};
}

inline std::string to_str(std::chrono::year_month_day d) {
    std::ostringstream out;
    // Zero-padded ISO yyyy-mm-dd: the engine's bar_time parser needs this exact shape.
    out << std::setfill('0') << std::setw(4) << static_cast<int>(d.year()) << '-' << std::setw(2)
        << static_cast<unsigned>(d.month()) << '-' << std::setw(2) << static_cast<unsigned>(d.day());
    return out.str();
}

class Suite {
public:
    Suite(std::string name, const std::string& banner) : name_(std::move(name)) {
        std::cout << "\n--- " << banner << " ---\n";
    }

    void check(bool condition, const std::string& what) {
        ++checks_;
        if (!condition) {
            ++failures_;
            std::cerr << "  FAIL: " << what << "\n";
        }
    }

    // Relative-or-absolute closeness (whichever is looser, scaled by max(1,|want|)).
    // Infinities must match exactly; NaN never matches.
    void near(double got, double want, double tol, const std::string& what) {
        ++checks_;
        bool ok;
        if (std::isnan(got) || std::isnan(want)) {
            ok = false;
        } else if (std::isinf(got) || std::isinf(want)) {
            ok = (got == want);
        } else {
            ok = std::abs(got - want) <= tol * std::max(1.0, std::abs(want));
        }
        if (!ok) {
            ++failures_;
            std::cerr << "  FAIL: " << what << " -- got " << got << ", expected " << want << "\n";
        }
    }

    template <class A, class B>
    void eq(const A& got, const B& want, const std::string& what) {
        ++checks_;
        if (!(got == want)) {
            ++failures_;
            std::cerr << "  FAIL: " << what << " -- got " << got << ", expected " << want << "\n";
        }
    }

    void date_eq(std::chrono::year_month_day got, std::chrono::year_month_day want, const std::string& what) {
        ++checks_;
        if (got != want) {
            ++failures_;
            std::cerr << "  FAIL: " << what << " -- got " << to_str(got) << ", expected " << to_str(want) << "\n";
        }
    }

    void note(const std::string& text) { std::cout << "  " << text << "\n"; }

    int finish() {
        if (checks_ == 0) {
            std::cerr << "  FAIL: " << name_ << " ran zero checks\n";
            ++failures_;
        }
        if (failures_ == 0) {
            std::cout << name_ << ": " << checks_ << " checks passed.\n";
        } else {
            std::cout << name_ << ": " << failures_ << " of " << checks_ << " check(s) FAILED.\n";
        }
        return failures_;
    }

    int checks() const { return checks_; }
    int failures() const { return failures_; }

private:
    std::string name_;
    int checks_ = 0;
    int failures_ = 0;
};

}  // namespace testutil
