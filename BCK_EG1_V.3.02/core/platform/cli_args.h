// Shared argument handling for the CLI entry points.
//
// Header-only: these are a few lines each and every CLI main() wants them, so
// there is nothing to link.
#pragma once

#include <string>
#include <vector>

namespace core::platform {

// True if --no-charts appears anywhere in the arguments. Position-independent
// so it works for the CLIs that also take a symbol and those that take none.
inline bool has_no_charts_flag(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--no-charts") return true;
    }
    return false;
}

// True if `flag` (e.g. "--no-take-profit-comparison") appears anywhere in the arguments.
inline bool has_flag(int argc, char** argv, const char* flag) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == flag) return true;
    }
    return false;
}

// First argument that isn't a --flag (the symbol/strategy name, for the CLIs
// that take one), or an empty string when there is none. Scanning rather
// than taking argv[1] keeps `cli --no-charts XAUUSD` and `cli XAUUSD
// --no-charts` equivalent. --broker takes a value (e.g. "IC Markets") that
// itself doesn't start with "--", so it's explicitly skipped along with the
// flag -- otherwise `cli --broker "IC Markets" MyStrategy` would misread the
// broker name as the positional argument.
inline std::string first_positional_arg(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--broker") {
            ++i;  // skip its value too
            continue;
        }
        if (arg.rfind("--", 0) != 0) return arg;
    }
    return {};
}

// Every value following an occurrence of `flag` (e.g. "--broker"), in the
// order given. Supports repeating the flag (--broker X --broker Y) to pass
// several values without inventing a delimiter-escaping convention for a
// single comma-separated argument.
inline std::vector<std::string> collect_flag_values(int argc, char** argv, const std::string& flag) {
    std::vector<std::string> out;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == flag && i + 1 < argc) {
            out.push_back(argv[++i]);
        }
    }
    return out;
}

}  // namespace core::platform
