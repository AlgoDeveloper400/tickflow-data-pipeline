// Run identity: every distinct test gets its own results folder, named
//     <strategy>_<account size>_<id>      e.g.  sample_momentum_200k_3fa91c2e
// where <id> is a short fingerprint of EVERYTHING that decides the results: config.json, the strategy's own
// config.json, and the CONTENT of the strategy's signal files. Same settings + same signals -> same id -> the
// same folder (it is simply replaced by the rerun, so no duplicates); change one setting, or retrain the
// signals, and a new folder appears next to it. Each folder carries RUN_SETTINGS.txt (every parameter, readable)
// and run_manifest.json; <output_root>/run_index.csv lists every run so "has this test been run before?" is
// one look. See also core/config/config_loader.py's get_run_folder_name() -- the Python side only READS the
// name this module decided (environment variable BCK_RUN_FOLDER, else <output_root>/latest_run.json).
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace core::config {

// "200k", "1.5M", "950" -- the account size as it appears in the folder name.
std::string format_account_label(double usd);

// Hex fingerprint (first 8 chars of a 64-bit FNV-1a) of arbitrary text.
std::string fingerprint_text(const std::string& text);

// The settings that identify a run: both config files with every "_comment*" key removed and the things that
// do NOT change results or that the pipeline flips mid-run left out -- paths.output_root / comparisons_root
// (where results go), coin_flip_baseline.enabled and enable_iceberg (the pipeline's own on/off steps; their
// results live in sibling trees INSIDE the same run folder). Returned as {"config": ..., "strategy_config": ...}.
nlohmann::json build_run_settings(const nlohmann::json& root_config, const nlohmann::json& strategy_config);

// The id: fingerprint of the settings plus the data fingerprint (signals + specs, joined by the caller).
std::string compute_run_id(const nlohmann::json& settings, const std::string& data_hash);

struct SignalFile {
    std::string path;  // relative to the strategy's signal_root, '/' separators
    std::uintmax_t size = 0;
    std::string hash;  // FNV-1a of the file's bytes, 16 hex chars
};

// Every file under `signal_root` (recursive; desktop.ini/Thumbs.db/.DS_Store/~$ temp files ignored), sorted by
// relative path, each with the hash of its CONTENT -- a regenerated-but-identical file hashes the same, a changed
// byte does not (modified dates are deliberately not used).
std::vector<SignalFile> collect_signal_files(const std::filesystem::path& signal_root);

// One fingerprint over the files' paths + content hashes + sizes ("none" when there are no files).
std::string signals_fingerprint(const std::vector<SignalFile>& files);

// The selected broker's specs.csv for each symbol: path "<symbol>/specs.csv", hash of its content, or hash
// "MISSING" (size 0) when that broker has no spec file for the symbol -- the engine then skips the symbol, and
// RUN_SETTINGS.txt says so. Editing a specs.csv (lot caps, margin ...) changes results, so it changes the id too.
std::vector<SignalFile> collect_spec_files(const std::filesystem::path& broker_specs_dir,
                                           const std::vector<std::string>& symbols);

struct RunIdentity {
    std::string broker;
    std::string strategy;
    double account_usd = 0.0;
    std::string account_label;
    std::string signals_hash;  // fingerprint of every signal file's content
    std::string specs_hash;    // fingerprint of the selected broker's specs files (+ which are missing)
    std::string id;
    std::string folder_name;   // <strategy>_<account>_<id>
    nlohmann::json settings;   // build_run_settings(...)
    std::vector<SignalFile> signal_files;
    std::vector<SignalFile> spec_files;
};

// Reads config.json (through the cached config), the active strategy's config.json and its signal files and
// works the identity out. No side effects, never throws on missing optional pieces.
RunIdentity compute_run_identity();

// The results-folder name of THIS run, decided once per process: the first call works the identity out, creates
// the run folder, writes RUN_SETTINGS.txt / run_manifest.json, refreshes run_index.csv + latest_run.json, prints
// whether this exact test was run before, and exports BCK_RUN_FOLDER so child processes (the iceberg step, the
// Python chart/analysis scripts) use the very same folder. If BCK_RUN_FOLDER is already set (a parent process did
// all this), that name is returned untouched. Replaces get_strategy_name() wherever a RESULTS path is built.
std::string get_run_folder_name();

}  // namespace core::config
