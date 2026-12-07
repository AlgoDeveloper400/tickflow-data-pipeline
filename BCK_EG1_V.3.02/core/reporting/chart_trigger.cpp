#include "core/reporting/chart_trigger.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>

// Injected by CMake (see CMakeLists.txt's configure_engine_target) so this
// resolves regardless of the process's current working directory.
#ifndef PROJECT_ROOT_DIR
#define PROJECT_ROOT_DIR "."
#endif

namespace core::reporting {

namespace {
bool g_charts_enabled = true;
}  // namespace

void set_charts_enabled(bool enabled) { g_charts_enabled = enabled; }
bool charts_enabled() { return g_charts_enabled; }

bool generate_charts(const std::string& label, const std::string& phase, const std::string& tree) {
    if (!g_charts_enabled) return true;
    std::ostringstream cmd;
    cmd << "python \"" << PROJECT_ROOT_DIR << "/core/reporting/generate_charts.py\" \"" << label << "\" \"" << phase
        << "\"";
    if (tree != "standard") cmd << " --tree \"" << tree << "\"";

    std::cout << "\nGenerating charts for " << label << " (" << phase << ")...\n";
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0) {
        std::cerr << "Chart generation failed (exit code " << rc
                   << ") -- CSV output above is still valid. Re-run manually:\n  " << cmd.str() << "\n";
        return false;
    }
    return true;
}

bool generate_combined_charts(const std::filesystem::path& combined_dir, const std::string& label,
                               bool out_of_sample) {
    if (!g_charts_enabled) return true;
    // Nothing was stitched (a phase with no trades) — not an error.
    if (!std::filesystem::exists(combined_dir / "csv" / "all_windows.csv")) {
        return true;
    }

    std::ostringstream cmd;
    cmd << "python \"" << PROJECT_ROOT_DIR << "/core/reporting/generate_charts.py\" --combined \""
        << combined_dir.string() << "\" \"" << label << "\"";
    if (out_of_sample) {
        cmd << " --out-of-sample";
    }

    std::cout << "\nGenerating charts for " << label << " (" << combined_dir.string() << ")...\n";
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0) {
        std::cerr << "Chart generation failed (exit code " << rc
                   << ") -- CSV output above is still valid. Re-run manually:\n  " << cmd.str() << "\n";
        return false;
    }
    return true;
}

bool generate_phase_overview(const std::filesystem::path& phase_dir, const std::string& label,
                              const std::string& phase) {
    if (!g_charts_enabled) return true;
    // A phase with no windows writes no summary — not an error.
    if (!std::filesystem::exists(phase_dir / "summary_by_window.csv")) {
        return true;
    }

    std::ostringstream cmd;
    cmd << "python \"" << PROJECT_ROOT_DIR << "/core/rolling/generate_overview.py\" \"" << phase_dir.string() << "\" \""
        << label << "\" \"" << phase << "\"";

    std::cout << "\nGenerating window overview for " << label << " (" << phase << ")...\n";
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0) {
        std::cerr << "Overview generation failed (exit code " << rc
                   << ") -- CSV output above is still valid. Re-run manually:\n  " << cmd.str() << "\n";
        return false;
    }
    return true;
}

bool generate_rolling_reports(const std::filesystem::path& rolling_root, const std::string& label) {
    if (!g_charts_enabled) {
        std::cout << "\nCharts skipped (--no-charts). Draw them later with:\n  python \"" << PROJECT_ROOT_DIR
                   << "/core/rolling/generate_rolling_reports.py\" \"" << rolling_root.string() << "\" \"" << label
                   << "\"\n";
        return true;
    }
    if (!std::filesystem::exists(rolling_root)) {
        return true;
    }

    std::ostringstream cmd;
    cmd << "python \"" << PROJECT_ROOT_DIR << "/core/rolling/generate_rolling_reports.py\" \"" << rolling_root.string()
        << "\" \"" << label << "\"";

    std::cout << "\nGenerating charts and overviews for " << label << "...\n";
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0) {
        std::cerr << "Report generation failed (exit code " << rc
                   << ") -- CSV output above is still valid. Re-run manually:\n  " << cmd.str() << "\n";
        return false;
    }
    return true;
}

bool generate_sizing_charts(const std::filesystem::path& sizing_root, const std::string& symbol) {
    if (!g_charts_enabled) {
        std::cout << "\nCharts skipped (--no-charts). Draw them later with:\n  python \"" << PROJECT_ROOT_DIR
                   << "/core/sizing/generate_sizing_charts.py\" \"" << sizing_root.string() << "\" \"" << symbol
                   << "\"\n";
        return true;
    }
    if (!std::filesystem::exists(sizing_root / "csv" / "sweep_results.csv")) {
        return true;
    }

    std::ostringstream cmd;
    cmd << "python \"" << PROJECT_ROOT_DIR << "/core/sizing/generate_sizing_charts.py\" \"" << sizing_root.string()
        << "\" \"" << symbol << "\"";

    std::cout << "\nGenerating sizing sweep charts for " << symbol << "...\n";
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0) {
        std::cerr << "Chart generation failed (exit code " << rc
                   << ") -- CSV output above is still valid. Re-run manually:\n  " << cmd.str() << "\n";
        return false;
    }
    return true;
}

bool generate_breakeven_trailing_charts(const std::filesystem::path& breakeven_trailing_root,
                                         const std::string& symbol) {
    if (!g_charts_enabled) {
        std::cout << "\nCharts skipped (--no-charts). Draw them later with:\n  python \"" << PROJECT_ROOT_DIR
                   << "/core/sizing/generate_breakeven_trailing_charts.py\" \"" << breakeven_trailing_root.string()
                   << "\" \"" << symbol << "\"\n";
        return true;
    }
    if (!std::filesystem::exists(breakeven_trailing_root / "csv" / "sweep_results.csv")) {
        return true;
    }

    std::ostringstream cmd;
    cmd << "python \"" << PROJECT_ROOT_DIR << "/core/sizing/generate_breakeven_trailing_charts.py\" \""
        << breakeven_trailing_root.string() << "\" \"" << symbol << "\"";

    std::cout << "\nGenerating breakeven/trailing sweep charts for " << symbol << "...\n";
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0) {
        std::cerr << "Chart generation failed (exit code " << rc
                   << ") -- CSV output above is still valid. Re-run manually:\n  " << cmd.str() << "\n";
        return false;
    }
    return true;
}

}  // namespace core::reporting
