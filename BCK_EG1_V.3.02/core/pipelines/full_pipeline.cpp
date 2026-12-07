#include "core/pipelines/full_pipeline.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "nlohmann/json.hpp"

#include "core/config/config_loader.h"
#include "core/config/run_identity.h"
#include "core/data/data_loader.h"
#include "core/pipelines/multi_backtest_runner.h"
#include "core/pipelines/run_context.h"
#include "core/reporting/chart_trigger.h"
#include "core/rolling/rolling_pipeline.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

// PROJECT_ROOT_DIR is injected by CMake (see CMakeLists.txt) so config.json
// and the sibling CLIs/scripts resolve correctly regardless of the process's
// current working directory -- same convention as config_loader.cpp and
// core/reporting/chart_trigger.cpp.
#ifndef PROJECT_ROOT_DIR
#define PROJECT_ROOT_DIR "."
#endif

namespace core::pipelines {

namespace {

namespace fs = std::filesystem;

std::string read_file(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open " + path.string());
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Validates the new text is still well-formed JSON before ever touching the
// file on disk -- these config files are hand-maintained (comments-as-keys,
// deliberate formatting), so a bug in the text surgery below must fail loud
// rather than leave config.json half-written or silently corrupted.
void write_file(const fs::path& path, const std::string& content) {
    const auto validated = nlohmann::json::parse(content);  // throws nlohmann::json::parse_error on malformed JSON
    (void)validated;
    // Write to a sibling temp file, then swap it in. Truncating the real file
    // in place left config.json EMPTY (0 bytes) when a run was killed between
    // the truncate and the write (2026-10-15); a rename never exposes a
    // half-written file -- the old content stays until the new one is whole.
    fs::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f.is_open()) {
            throw std::runtime_error("Cannot write " + tmp.string());
        }
        f << content;
        f.flush();
        if (!f) {
            throw std::runtime_error("Failed writing " + tmp.string());
        }
    }
    fs::rename(tmp, path);  // replaces the existing file on Windows
}

// Text-surgery edit of ONE boolean field, scoped to the first top-level
// object named `block_key` (e.g. "coin_flip_baseline", "trading") -- so a
// key name that recurs elsewhere in the file (like "enabled") is never
// touched outside its own block. Brace-depth counting from the block's
// opening '{' finds the matching close, exactly like a hand parser would;
// deliberately not a full JSON round-trip (nlohmann::json::dump() would
// reorder keys and reformat the whole file, destroying the hand-authored
// layout and "_comment_*" documentation style config.json uses throughout).
std::string set_bool_in_block(const std::string& text, const std::string& block_key, const std::string& field,
                               bool value) {
    const std::string block_pat = "\"" + block_key + "\"";
    const size_t key_pos = text.find(block_pat);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("Block '" + block_key + "' not found");
    }
    const size_t brace_open = text.find('{', key_pos);
    if (brace_open == std::string::npos) {
        throw std::runtime_error("Block '" + block_key + "' has no opening brace");
    }
    int depth = 1;
    size_t i = brace_open + 1;
    for (; i < text.size() && depth > 0; ++i) {
        if (text[i] == '{') ++depth;
        else if (text[i] == '}') --depth;
    }
    if (depth != 0) {
        throw std::runtime_error("Block '" + block_key + "' has no matching closing brace");
    }
    const size_t brace_close = i; // one past the matching '}'

    const std::string field_pat = "\"" + field + "\"";
    const size_t field_pos = text.find(field_pat, brace_open);
    if (field_pos == std::string::npos || field_pos >= brace_close) {
        throw std::runtime_error("Field '" + field + "' not found inside block '" + block_key + "'");
    }
    const size_t colon = text.find(':', field_pos + field_pat.size());
    if (colon == std::string::npos || colon >= brace_close) {
        throw std::runtime_error("Malformed field '" + field + "' (no ':')");
    }
    size_t val_start = colon + 1;
    while (val_start < text.size() && std::isspace(static_cast<unsigned char>(text[val_start]))) ++val_start;
    size_t val_end = val_start;
    while (val_end < text.size() && std::isalpha(static_cast<unsigned char>(text[val_end]))) ++val_end;
    const std::string old_token = text.substr(val_start, val_end - val_start);
    if (old_token != "true" && old_token != "false") {
        throw std::runtime_error("Field '" + field + "' isn't a bare true/false literal (got '" + old_token + "')");
    }

    return text.substr(0, val_start) + (value ? "true" : "false") + text.substr(val_end);
}

// Text-surgery edit of a top-level `"field": "..."` string value (no block
// scoping needed -- "strategy_name" is unique at config.json's root).
std::string set_string_field(const std::string& text, const std::string& field, const std::string& value) {
    const std::string field_pat = "\"" + field + "\"";
    const size_t field_pos = text.find(field_pat);
    if (field_pos == std::string::npos) {
        throw std::runtime_error("Field '" + field + "' not found");
    }
    const size_t colon = text.find(':', field_pos + field_pat.size());
    if (colon == std::string::npos) {
        throw std::runtime_error("Malformed field '" + field + "' (no ':')");
    }
    const size_t quote1 = text.find('"', colon + 1);
    if (quote1 == std::string::npos) {
        throw std::runtime_error("Field '" + field + "' isn't a quoted string");
    }
    const size_t quote2 = text.find('"', quote1 + 1);
    if (quote2 == std::string::npos) {
        throw std::runtime_error("Field '" + field + "' has no closing quote");
    }
    return text.substr(0, quote1 + 1) + value + text.substr(quote2);
}

fs::path root_config_path() { return fs::path(PROJECT_ROOT_DIR) / "config.json"; }

fs::path strategy_config_path(const std::string& strategy_name) {
    return fs::path(PROJECT_ROOT_DIR) / "strategies" / strategy_name / "config.json";
}

// Every setter below re-reads config.json back into core::config's own
// cached singleton right after writing it. Harmless for the subprocess
// steps (they read the file fresh from disk at their own startup regardless
// of what this process's cache thinks) and essential for the in-process
// steps added 2026-10-10 (core::pipelines::run_multi_backtest_now() /
// core::rolling::run_rolling_validation_portfolio() read config through
// that SAME cache, in THIS process, with no subprocess restart to force a
// fresh read) -- see core/config/config_loader.h's reload_config() doc
// comment for the full reasoning.
void set_strategy_name(const std::string& strategy_name) {
    const auto path = root_config_path();
    write_file(path, set_string_field(read_file(path), "strategy_name", strategy_name));
    core::config::reload_config();
}

void set_coin_flip_enabled(bool value) {
    const auto path = root_config_path();
    write_file(path, set_bool_in_block(read_file(path), "coin_flip_baseline", "enabled", value));
    core::config::reload_config();
}

void set_iceberg_enabled(const std::string& strategy_name, bool value) {
    const auto path = strategy_config_path(strategy_name);
    write_file(path, set_bool_in_block(read_file(path), "trading", "enable_iceberg", value));
    // Deliberately NO reload_config() here, and the iceberg backtest step
    // below is deliberately left running as a SUBPROCESS (not moved
    // in-process like the baseline/coin-flip steps) -- enable_iceberg lives
    // in the STRATEGY's own config.json, and every registered strategy's
    // signal_provider.cpp caches that file in a `static const nlohmann::json
    // cfg = [...]()` Meyer's singleton that reads ONCE PER PROCESS and never
    // again, underneath a SECOND unordered_map cache keyed by symbol
    // (symbol_trading_cfg()) that wouldn't even re-consult the first one on
    // a cache hit. Toggling this value on disk mid-process and expecting an
    // in-process simulation call to see it would silently keep reading the
    // OLD value -- no error, just a backtest that never actually enables
    // iceberg. A fresh subprocess sides-steps this entirely (confirmed via
    // code reading 2026-10-10, not fixed here: changing 4 strategies' signal
    // loading cache behavior, some of it touched by rolling validation's
    // parallel window jobs, is a bigger and riskier change than this
    // in-process speedup is worth taking on right now).
}

// Directory this running executable itself lives in. Every CLI target in
// CMakeLists.txt lands in the same per-config output directory, so the
// sibling .exe files this orchestrator shells out to are always right next
// to it -- resolving via the process's own path is robust across
// Debug/Release/RelWithDebInfo/MinSizeRel instead of guessing a folder name.
fs::path self_exe_dir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n == 0 || n == MAX_PATH) {
        throw std::runtime_error("Could not resolve this executable's own path (GetModuleFileNameW failed)");
    }
    return fs::path(buf).parent_path();
#else
    return fs::current_path();
#endif
}

// std::system() on Windows runs the string via `cmd.exe /c <cmdline>`. When
// <cmdline> both starts AND ends with a single '"' pair (exactly what a
// quoted path-with-spaces produces on its own, e.g. "C:\...\foo.exe"),
// cmd.exe's own quirk strips that outer pair before parsing -- which then
// breaks on the embedded spaces. Wrapping in one MORE pair of quotes stops
// cmd.exe from stripping (it only strips when there are exactly 2 quote
// characters total) so the inner quoted path survives intact. python-prefixed
// commands elsewhere in this repo (chart_trigger.cpp) don't need this because
// their command line starts with the unquoted word "python", not a quote.
bool run_exe(const fs::path& exe_path, const std::string& label, bool charts_enabled,
             const std::string& positional_arg = "", const std::string& extra_args = "") {
    if (!fs::exists(exe_path)) {
        std::cerr << label << ": missing executable " << exe_path.string() << "\n";
        return false;
    }
    std::string cmd = "\"" + exe_path.string() + "\"";
    if (!positional_arg.empty()) cmd += " \"" + positional_arg + "\"";
    if (!charts_enabled) cmd += " --no-charts";
    if (!extra_args.empty()) cmd += " " + extra_args;
    const std::string wrapped = "\"" + cmd + "\"";

    std::cout << "\n--- " << label << " ---\n";
    int rc = std::system(wrapped.c_str());
    // A process that CRASHED (fail-fast 0xC0000409, access violation 0xC0000005, out-of-memory 0xC0000017) is
    // retried once -- those are transient system conditions (e.g. memory pressure), whereas an ordinary non-zero
    // exit is a real error and is not retried.
    if (rc == -1073740791 || rc == -1073741819 || rc == -1073741801) {
        std::cerr << label << " crashed (exit code " << rc << ") -- retrying once\n";
        rc = std::system(wrapped.c_str());
    }
    if (rc != 0) {
        std::cerr << label << " failed (exit code " << rc << ")\n";
        return false;
    }
    return true;
}

bool run_python(const std::string& script_rel_path, const std::vector<std::string>& args, const std::string& label) {
    std::ostringstream cmd;
    cmd << "python \"" << PROJECT_ROOT_DIR << "/" << script_rel_path << "\"";
    for (const auto& a : args) cmd << " \"" << a << "\"";

    std::cout << "\n--- " << label << " ---\n";
    const int rc = std::system(cmd.str().c_str());
    if (rc != 0) {
        std::cerr << label << " failed (exit code " << rc << ")\n";
        return false;
    }
    return true;
}

// In-process equivalents of run_exe(backtest_exe, ...) / run_exe(rolling_exe,
// ...), added 2026-10-10 so the tick-data cache (core/data/data_loader.cpp,
// keyed by symbol+year+week -- broker-independent) survives across repeated
// calls within the SAME process instead of cold-starting in a fresh
// subprocess every time. Used for the baseline and coin-flip steps (both
// only depend on ROOT config.json values -- strategy_name, paths.broker,
// coin_flip_baseline.enabled -- all safely re-readable via reload_config()).
// Deliberately NOT used for the iceberg step -- see set_iceberg_enabled()'s
// doc comment for exactly why that one stays a subprocess.
//
// A caught exception is treated as a failure (matching run_exe()'s
// contract: log it, return false, let the caller decide whether that's
// fatal) rather than letting it propagate and take down the whole
// orchestrator -- the same reason run_exe() used a subprocess in the first
// place, just recovered in-process instead of via process isolation. This
// does NOT catch a true crash (access violation, stack overflow) the way a
// separate process would; only C++ exceptions.
bool run_backtest_in_process(const std::string& label) {
    std::cout << "\n--- " << label << " ---\n";
    try {
        return core::pipelines::run_multi_backtest_now();
    } catch (const std::exception& exc) {
        std::cerr << label << " failed: " << exc.what() << "\n";
        return false;
    }
}

bool run_rolling_in_process(const std::string& label) {
    std::cout << "\n--- " << label << " ---\n";
    try {
        const auto symbols = core::pipelines::forced_multi_asset_symbols();
        if (symbols.empty()) {
            std::cerr << label << ": no multi_asset.symbols configured in config.json (after exclude_symbols).\n";
            return false;
        }
        core::rolling::run_rolling_validation_portfolio(symbols);
        return true;
    } catch (const std::exception& exc) {
        std::cerr << label << " failed: " << exc.what() << "\n";
        return false;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Take profit ON vs OFF comparison step.
//
// Same shape as the iceberg step (flip ONE switch in the strategy's own config.json, run a fresh subprocess
// backtest -- the signal providers cache that file per process -- restore the switch, compare), with three
// differences that exist to keep real results safe:
//   * enable_take_profit IS part of the run id (unlike enable_iceberg), so the flipped run gets its own
//     results folder on its own -- and that run is also pointed at a separate "Take Profit Test Runs" tree
//     (root config's paths.output_root, which is NOT part of the run id), so the real results folder never
//     gains a second, partial strategy folder and latest_run.json is never repointed;
//   * the subprocess must NOT inherit BCK_RUN_FOLDER (it would then write into THIS run's folder);
//   * everything edited is recorded in a small state file first and put back afterwards -- by a guard that
//     also runs on exceptions -- and recover_interrupted_take_profit_step() repairs a crashed earlier run at
//     the start of the next pipeline run. Only the two fields touched are ever edited or restored, so any
//     other edits made to the config files in the meantime are kept.
// The comparison itself is scripts/15_take_profit_comparison.py --pipeline <strategy>; its charts land in
// this run's own folder: <run folder>/Take Profit Comparison/.
fs::path take_profit_state_path() { return fs::path(PROJECT_ROOT_DIR) / ".take_profit_step_state.json"; }

// JSON text of a string value without the surrounding quotes -- what set_string_field() writes verbatim.
std::string json_escaped(const std::string& s) {
    const std::string dumped = nlohmann::json(s).dump();
    return dumped.substr(1, dumped.size() - 2);
}

void restore_take_profit_fields(const nlohmann::json& state) {
    const std::string strategy = state.at("strategy").get<std::string>();
    const auto strat_path = strategy_config_path(strategy);
    if (fs::exists(strat_path)) {
        write_file(strat_path, set_bool_in_block(read_file(strat_path), "trading", "enable_take_profit",
                                                 state.at("enable_take_profit").get<bool>()));
    }
    const auto root_path = root_config_path();
    write_file(root_path, set_string_field(read_file(root_path), "output_root",
                                           json_escaped(state.at("output_root").get<std::string>())));
}

void recover_interrupted_take_profit_step() {
    const auto path = take_profit_state_path();
    if (!fs::exists(path)) return;
    try {
        const auto state = nlohmann::json::parse(read_file(path));
        restore_take_profit_fields(state);
        fs::remove(path);
        std::cout << "NOTE: a previous take profit step was interrupted -- config.json's output_root and "
                  << state.at("strategy").get<std::string>() << "'s enable_take_profit were put back as they were.\n";
    } catch (const std::exception& exc) {
        std::cerr << "!! Could not repair an interrupted take profit step (" << exc.what() << "). Check config.json's "
                  << "paths.output_root and the strategy's trading.enable_take_profit by hand; state file: " << path.string() << "\n";
    }
}

// Puts everything back when it goes out of scope, however the step ends.
struct TakeProfitStepGuard {
    nlohmann::json state;
    std::string saved_run_folder;
    bool had_run_folder = false;
    bool active = false;

    void set_env(const char* value) {
#ifdef _WIN32
        _putenv_s("BCK_RUN_FOLDER", value);  // empty string removes the variable
#else
        if (*value) setenv("BCK_RUN_FOLDER", value, 1); else unsetenv("BCK_RUN_FOLDER");
#endif
    }

    void restore() noexcept {
        if (!active) return;
        active = false;
        try {
            set_env(had_run_folder ? saved_run_folder.c_str() : "");
            restore_take_profit_fields(state);
            fs::remove(take_profit_state_path());
        } catch (const std::exception& exc) {
            std::cerr << "!! Could not restore config after the take profit step (" << exc.what() << "). It will be repaired "
                      << "automatically at the start of the next pipeline run (state file: " << take_profit_state_path().string() << ").\n";
        }
    }
    ~TakeProfitStepGuard() { restore(); }
};

bool run_take_profit_step(const std::string& strategy_name, const fs::path& backtest_exe) {
    std::cout << "\n--- Take profit comparison ---\n";
    const auto strat_path = strategy_config_path(strategy_name);
    const auto root_path = root_config_path();

    bool original_tp = false;
    std::string raw_output_root;
    try {
        const auto strat = nlohmann::json::parse(read_file(strat_path));
        if (!strat.contains("trading") || !strat["trading"].contains("enable_take_profit") ||
            !strat["trading"]["enable_take_profit"].is_boolean()) {
            std::cout << "Skipping take profit comparison -- " << strategy_name
                      << "'s config.json has no trading.enable_take_profit true/false switch.\n";
            return false;
        }
        original_tp = strat["trading"]["enable_take_profit"].get<bool>();
        raw_output_root = nlohmann::json::parse(read_file(root_path)).at("paths").at("output_root").get<std::string>();
    } catch (const std::exception& exc) {
        std::cerr << "Skipping take profit comparison -- could not read the configs (" << exc.what() << ").\n";
        return false;
    }

    // Test runs go beside (never inside) the real results: <Backtest Results>/Take Profit Test Runs/<broker>/.
    const fs::path real_root(core::config::get_paths().output_root);
    const std::string test_root = (real_root.parent_path() / "Take Profit Test Runs").string();

    TakeProfitStepGuard guard;
    guard.state = {{"strategy", strategy_name}, {"enable_take_profit", original_tp}, {"output_root", raw_output_root}};
    {
        // State file first, so an interruption at any later point can be repaired.
        std::ofstream f(take_profit_state_path(), std::ios::binary | std::ios::trunc);
        f << guard.state.dump(2);
    }
    guard.active = true;
#ifdef _WIN32
    {
        char* buf = nullptr;
        std::size_t len = 0;
        if (_dupenv_s(&buf, &len, "BCK_RUN_FOLDER") == 0 && buf != nullptr) {
            guard.had_run_folder = true;
            guard.saved_run_folder = buf;
            std::free(buf);
        }
    }
#else
    if (const char* inherited = std::getenv("BCK_RUN_FOLDER")) {
        guard.had_run_folder = true;
        guard.saved_run_folder = inherited;
    }
#endif

    bool ran_ok = false;
    try {
        write_file(strat_path, set_bool_in_block(read_file(strat_path), "trading", "enable_take_profit", !original_tp));
        write_file(root_path, set_string_field(read_file(root_path), "output_root", json_escaped(test_root)));
        // Deliberately no reload_config(): this process keeps the ORIGINAL settings in memory; only the fresh
        // subprocess below reads the flipped files.
        core::data::clear_tick_cache();  // same memory reason as the iceberg step
        guard.set_env("");               // the subprocess must make its OWN run folder
        std::cout << "Backtesting the same signals with take profit " << (original_tp ? "OFF" : "ON")
                  << " (baseline ran with it " << (original_tp ? "ON" : "OFF") << ") into " << test_root << " ...\n";
        ran_ok = run_exe(backtest_exe, "Multi backtest (take profit flipped)", /*charts_enabled=*/false);
    } catch (const std::exception& exc) {
        std::cerr << "Take profit step failed: " << exc.what() << "\n";
    }
    guard.restore();  // configs and BCK_RUN_FOLDER back before anything else runs

    if (!ran_ok) {
        std::cout << "Skipping take profit comparison -- the flipped backtest failed.\n";
        return false;
    }
    return run_python("scripts/15_take_profit_comparison.py", {"--pipeline", strategy_name}, "Take profit comparison");
}

bool run_pipeline_steps(const std::string& strategy_name, bool charts_enabled, bool take_profit_comparison,
                        bool only_take_profit_comparison) {
    // Repair a take profit step that an earlier run left half-done BEFORE reading or pinning anything.
    recover_interrupted_take_profit_step();

    const auto strat_cfg_path = strategy_config_path(strategy_name);
    if (!fs::exists(strat_cfg_path)) {
        std::cerr << "Unknown strategy '" << strategy_name << "' -- no " << strat_cfg_path.string() << " found.\n";
        return false;
    }

    const auto bin_dir = self_exe_dir();
    const auto backtest_exe = bin_dir / "03_multi_backtest_cli.exe";

    std::cout << "\n=====================================================\n"
                 " Full pipeline -- strategy: " << strategy_name << "\n"
                 "=====================================================\n";

    // Baseline, coin-flip and rolling-validation steps all run IN-PROCESS
    // (core::reporting::set_charts_enabled() is the global every in-process
    // call reads instead of a --no-charts argv flag -- set it once, here,
    // for the whole run). Only the iceberg step still shells out to a fresh
    // subprocess -- see set_iceberg_enabled()'s doc comment for why.
    core::reporting::set_charts_enabled(charts_enabled);

    // Pin the config state this whole run assumes before touching anything:
    // active strategy set, both comparison toggles off (their "on" runs are
    // done explicitly, one step at a time, below).
    set_strategy_name(strategy_name);
    set_coin_flip_enabled(false);
    set_iceberg_enabled(strategy_name, false);

    // Name this run's results folder (strategy + account size + settings/signals id) now, up front: it prints
    // whether this exact test ran before, and every step below -- including the subprocesses and Python scripts,
    // which inherit it -- writes into that one folder.
    core::config::get_run_folder_name();

    // [1/7] Baseline multi (portfolio) backtest -- every later step reads
    // this tree (standard/MULTI_BACKTEST), directly or as half of a pair.
    std::cout << "\n[1/7] Multi backtest\n";
    if (!run_backtest_in_process("Multi backtest")) {
        std::cerr << "Multi backtest failed -- aborting the pipeline, every later step depends on this run.\n";
        return false;
    }

    // --take-profit-only: just the take profit comparison, right after the baseline backtest it needs.
    if (only_take_profit_comparison) {
        std::cout << "\n[take profit only] Take profit comparison\n";
        return run_take_profit_step(strategy_name, backtest_exe);
    }

    // [2/7] Baseline rolling validation -- feeds the stronger FTMO source and
    // the rolling half of the coin-flip comparison. Not fatal on its own:
    // the standard-backtest-only steps below can still run without it.
    std::cout << "\n[2/7] Rolling validation\n";
    const bool rolling_ok = run_rolling_in_process("Rolling validation");
    if (!rolling_ok) {
        std::cerr << "Rolling validation failed -- continuing without it (the rolling-based comparisons below "
                     "will be skipped; FTMO still runs on the standard backtest alone).\n";
    }

    // [3/7] Portfolio Monte Carlo on the baseline backtest (step 1).
    std::cout << "\n[3/7] Portfolio Monte Carlo\n";
    run_python("scripts/05_multi_monte_carlo.py", {}, "Portfolio Monte Carlo");

    // [4/7] Coin-flip baseline comparison -- needs a SECOND pair of runs
    // with coin_flip_baseline.enabled=true, then the toggle restored before
    // comparing (06_coin_flip_comparison.py just reads whatever trees exist).
    std::cout << "\n[4/7] Coin-flip baseline comparison\n";
    set_coin_flip_enabled(true);
    const bool cf_backtest_ok = run_backtest_in_process("Multi backtest (coin-flip)");
    bool cf_rolling_ok = false;
    if (rolling_ok) {
        cf_rolling_ok = run_rolling_in_process("Rolling validation (coin-flip)");
    } else {
        std::cout << "Skipping rolling validation (coin-flip) -- baseline rolling validation didn't complete.\n";
    }
    set_coin_flip_enabled(false);

    if (cf_backtest_ok) {
        run_python("scripts/06_coin_flip_comparison.py", {"MULTI_BACKTEST", "--mode", "all"},
                    "Coin-flip comparison (standard)");
    } else {
        std::cout << "Skipping coin-flip standard comparison -- the coin-flip backtest run failed.\n";
    }
    if (cf_rolling_ok) {
        run_python("scripts/06_coin_flip_comparison.py", {"MULTI_ROLLING_VALIDATION", "--mode", "all"},
                    "Coin-flip comparison (rolling)");
    }

    // [5/7] Iceberg vs normal comparison -- needs a SECOND backtest with
    // this strategy's own enable_iceberg=true, then restored before
    // comparing. Standard-only (no rolling-validation counterpart exists).
    std::cout << "\n[5/7] Iceberg vs normal comparison\n";
    set_iceberg_enabled(strategy_name, true);
    // The iceberg run is a subprocess that loads its own ticks; this process's warm tick cache (~19 GB) is not
    // needed again, and holding it on top of the child's exceeded the system's memory limit (crash 2026-10-26).
    core::data::clear_tick_cache();
    const bool iceberg_backtest_ok = run_exe(backtest_exe, "Multi backtest (iceberg)", charts_enabled);
    set_iceberg_enabled(strategy_name, false);

    if (iceberg_backtest_ok) {
        run_python("scripts/07_iceberg_comparison.py", {"MULTI_BACKTEST"}, "Iceberg comparison");
    } else {
        std::cout << "Skipping iceberg comparison -- the iceberg backtest run failed.\n";
    }

    // [6/7] Take profit ON vs OFF -- needs a SECOND backtest with this strategy's enable_take_profit flipped
    // (see run_take_profit_step for how that is kept away from the real results and fully restored). Best
    // effort like every comparison here: a failure is logged and the pipeline carries on.
    if (take_profit_comparison) {
        std::cout << "\n[6/7] Take profit comparison\n";
        if (!run_take_profit_step(strategy_name, backtest_exe)) {
            std::cerr << "Take profit comparison did not complete -- continuing with the remaining steps.\n";
        }
    } else {
        std::cout << "\n[6/7] Take profit comparison -- skipped (--no-take-profit-comparison)\n";
    }

    // [7/7] FTMO stages/payouts -- reads the baseline trees from steps 1-2
    // AND, if step 5 produced one, the standard_iceberg tree too (a second,
    // iceberg-mode FTMO pass run alongside the baseline one, not instead of
    // it -- see 08_ftmo_stages_and_payouts.py). Must run after step 5 so that
    // tree already exists. Rolling validation's FTMO source stays baseline-
    // only: it has no iceberg-mode output folder (core/rolling/
    // rolling_output.cpp only branches on coin-flip mode).
    std::cout << "\n[7/7] FTMO stages and payouts\n";
    run_python("scripts/08_ftmo_stages_and_payouts.py", {}, "FTMO stages and payouts");

    // Last step: any output folder with trade data but missing charts (e.g. a chart step that died
    // half-way) gets them drawn now, so a finished run never leaves silent gaps. Skipped with --no-charts.
    if (charts_enabled) {
        run_python("core/reporting/chart_audit.py", {}, "Chart audit (draws any missing charts)");
    }

    std::cout << "\n=====================================================\n"
                 " Full pipeline complete -- strategy: " << strategy_name << "\n"
                 "=====================================================\n";
    return true;
}

}  // namespace

std::vector<std::string> discover_strategy_names() {
    std::vector<std::string> names;
    const auto strategies_dir = fs::path(PROJECT_ROOT_DIR) / "strategies";
    if (!fs::exists(strategies_dir)) return names;
    for (const auto& entry : fs::directory_iterator(strategies_dir)) {
        if (entry.is_directory() && fs::exists(entry.path() / "config.json")) {
            names.push_back(entry.path().filename().string());
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

bool run_full_pipeline(const std::string& strategy_name, bool charts_enabled, bool take_profit_comparison,
                       bool only_take_profit_comparison) {
    // The baseline / coin-flip / rolling steps run IN THIS PROCESS (that is what keeps the tick cache warm),
    // and every strategy's signal provider caches its own config and signal settings in function-local
    // statics the first time it is used -- reloading config.json afterwards does NOT clear them. So one
    // process can only ever run ONE strategy correctly: a second strategy would silently reuse the
    // first one's signals under its own name (that is exactly what happened to the 2026-10-21 all-strategies
    // run: one strategy came out with another strategy's trades). Refuse instead of producing wrong results.
    static std::string strategy_run_in_this_process;
    if (!strategy_run_in_this_process.empty() && strategy_run_in_this_process != strategy_name) {
        std::cerr << "Refusing to run '" << strategy_name << "' in the same process that already ran '"
                  << strategy_run_in_this_process << "' -- cached strategy settings would leak between them. "
                  << "Run each strategy in its own process (02_full_pipeline_all_strategies_cli does this).\n";
        return false;
    }
    strategy_run_in_this_process = strategy_name;
    return run_pipeline_steps(strategy_name, charts_enabled, take_profit_comparison, only_take_profit_comparison);
}

bool run_full_pipeline_all_strategies(bool charts_enabled, bool take_profit_comparison) {
    const auto strategy_names = discover_strategy_names();
    if (strategy_names.empty()) {
        std::cerr << "No strategies found under " << (fs::path(PROJECT_ROOT_DIR) / "strategies").string() << "\n";
        return false;
    }

    std::cout << "\n#####################################################\n"
                 "# Full pipeline -- ALL strategies (" << strategy_names.size() << "):\n";
    for (const auto& name : strategy_names) std::cout << "#   " << name << "\n";
    std::cout << "#####################################################\n";

    std::vector<std::string> succeeded;
    std::vector<std::string> failed;
    for (size_t i = 0; i < strategy_names.size(); ++i) {
        const auto& name = strategy_names[i];
        std::cout << "\n\n=====================================================\n"
                      " Strategy " << (i + 1) << "/" << strategy_names.size() << ": " << name << "\n"
                      "=====================================================\n";
        // Each strategy in its OWN process (01_full_pipeline_cli.exe) -- see run_full_pipeline() for why.
        if (run_exe(self_exe_dir() / "01_full_pipeline_cli.exe", "Full pipeline: " + name, charts_enabled, name,
                    take_profit_comparison ? "" : "--no-take-profit-comparison")) {
            succeeded.push_back(name);
        } else {
            failed.push_back(name);
            std::cerr << "Strategy '" << name << "' failed -- continuing with the remaining strategies.\n";
        }
    }

    std::cout << "\n\n#####################################################\n"
                 "# All strategies complete: " << succeeded.size() << " succeeded, " << failed.size() << " failed\n";
    for (const auto& name : succeeded) std::cout << "#   OK    " << name << "\n";
    for (const auto& name : failed) std::cout << "#   FAILED " << name << "\n";
    std::cout << "#####################################################\n";

    return failed.empty();
}

}  // namespace core::pipelines
