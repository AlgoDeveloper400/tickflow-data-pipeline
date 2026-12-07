#include "core/config/run_identity.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>

#include "core/config/config_loader.h"

// Injected by CMake so the strategy configs resolve from any working directory (same convention as
// config_loader.cpp).
#ifndef PROJECT_ROOT_DIR
#define PROJECT_ROOT_DIR "."
#endif

namespace core::config {

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

constexpr std::uint64_t kFnvBasis = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

std::uint64_t fnv_update(std::uint64_t h, const void* data, std::size_t n) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= kFnvPrime;
    }
    return h;
}

std::uint64_t fnv_text(std::uint64_t h, const std::string& s) { return fnv_update(h, s.data(), s.size()); }

std::string hex16(std::uint64_t h) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

// Every "_comment*" key (the documentation-as-keys convention of every config in this project) removed, at any
// depth -- editing a comment must never change a run's id.
json strip_comments(const json& j) {
    if (j.is_object()) {
        json out = json::object();
        for (const auto& [key, value] : j.items()) {
            if (key.rfind("_comment", 0) == 0) continue;
            out[key] = strip_comments(value);
        }
        return out;
    }
    if (j.is_array()) {
        json out = json::array();
        for (const auto& v : j) out.push_back(strip_comments(v));
        return out;
    }
    return j;
}

json read_json_file(const fs::path& path) {
    std::ifstream f(path);
    if (!f.is_open()) return json::object();
    try {
        json j;
        f >> j;
        return j;
    } catch (...) {
        return json::object();
    }
}

// Windows-illegal file-name characters -> '_', trailing dots/spaces dropped.
std::string sanitize_name(std::string s) {
    for (char& c : s) {
        if (std::strchr("<>:\"/\\|?*", c) != nullptr || static_cast<unsigned char>(c) < 32) c = '_';
    }
    while (!s.empty() && (s.back() == '.' || s.back() == ' ')) s.pop_back();
    return s;
}

std::string local_timestamp() {
    const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
    localtime_s(&tm, &t);
    std::ostringstream out;
    out << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
    return out.str();
}

// Write beside, then swap in -- never leaves a half-written file (same reason as full_pipeline.cpp's write_file).
void write_text_atomic(const fs::path& path, const std::string& text) {
    fs::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f.is_open()) throw std::runtime_error("cannot write " + tmp.string());
        f << text;
        f.flush();
        if (!f) throw std::runtime_error("failed writing " + tmp.string());
    }
    fs::rename(tmp, path);  // replaces the existing file on Windows
}

std::string read_env(const char* name) {
#ifdef _WIN32
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        std::string s(buf);
        std::free(buf);
        return s;
    }
    return "";
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

void export_env(const char* name, const std::string& value) {
#ifdef _WIN32
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

std::string format_usd_commas(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.0f", std::fabs(v));
    std::string digits = buf;
    std::string out;
    for (std::size_t i = 0; i < digits.size(); ++i) {
        if (i > 0 && (digits.size() - i) % 3 == 0) out += ',';
        out += digits[i];
    }
    return (v < 0 ? "-$" : "$") + out;
}

// A config value as plain text: strings as-is, numbers/bools as written, arrays of scalars comma-joined.
std::string jtext(const json& j) {
    if (j.is_string()) return j.get<std::string>();
    if (j.is_null()) return "";
    if (j.is_array()) {
        const bool all_scalar = std::all_of(j.begin(), j.end(), [](const json& e) { return !e.is_structured(); });
        if (all_scalar) {
            std::string out;
            for (const auto& e : j) out += (out.empty() ? "" : ", ") + jtext(e);
            return out;
        }
    }
    return j.dump();
}

const json* dig(const json& j, std::initializer_list<const char*> keys) {
    const json* cur = &j;
    for (const char* k : keys) {
        if (!cur->is_object()) return nullptr;
        const auto it = cur->find(k);
        if (it == cur->end()) return nullptr;
        cur = &*it;
    }
    return cur;
}

std::string dig_text(const json& j, std::initializer_list<const char*> keys) {
    const json* v = dig(j, keys);
    return v ? jtext(*v) : std::string();
}

}  // namespace

// (public -- see run_identity.h; tests/run_identity_test.cpp feeds them a temp folder)
std::vector<SignalFile> collect_signal_files(const std::filesystem::path& signal_root) {
    std::vector<SignalFile> files;
    std::error_code ec;
    if (!fs::is_directory(signal_root, ec)) return files;
    for (fs::recursive_directory_iterator it(signal_root, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const std::string name = it->path().filename().string();
        if (name == "desktop.ini" || name == "Thumbs.db" || name == ".DS_Store" || name.rfind("~$", 0) == 0) continue;
        SignalFile f;
        f.path = fs::relative(it->path(), signal_root, ec).generic_string();
        f.size = it->file_size(ec);
        std::ifstream in(it->path(), std::ios::binary);
        std::uint64_t h = kFnvBasis;
        std::vector<char> buf(1 << 16);
        while (in) {
            in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
            h = fnv_update(h, buf.data(), static_cast<std::size_t>(in.gcount()));
        }
        f.hash = hex16(h);
        files.push_back(std::move(f));
    }
    std::sort(files.begin(), files.end(), [](const SignalFile& a, const SignalFile& b) { return a.path < b.path; });
    return files;
}

std::string signals_fingerprint(const std::vector<SignalFile>& files) {
    if (files.empty()) return "none";
    std::uint64_t h = kFnvBasis;
    for (const auto& f : files) {
        h = fnv_text(h, f.path + '\0' + f.hash + '\0' + std::to_string(f.size) + '\0');
    }
    return hex16(h).substr(0, 8);
}

namespace {

// The handful of settings worth seeing at a glance in run_index.csv (everything is in RUN_SETTINGS.txt).
json build_summary(const json& settings) {
    const json& cfg = settings["config"];
    const json& sc = settings["strategy_config"];
    json s = json::object();
    s["broker"] = dig_text(cfg, {"paths", "broker"});
    s["execution_quality"] = dig_text(cfg, {"trading", "execution_quality"});
    s["leverage"] = dig_text(cfg, {"trading", "leverage"});

    const json* ls = dig(cfg, {"lot_scaling", "enabled"});
    if (ls && ls->is_boolean() && ls->get<bool>()) {
        s["lot_scaling"] = "on: +" + dig_text(cfg, {"lot_scaling", "scale_increase_pct"}) + "% lots per +" +
                           dig_text(cfg, {"lot_scaling", "scale_step_pct"}) + "% growth, pullback " +
                           dig_text(cfg, {"lot_scaling", "drawdown_reset_pct"});
    } else {
        s["lot_scaling"] = "off";
    }

    const json* sel = dig(sc, {"signal_selection", "enabled"});
    if (sel && sel->is_boolean() && sel->get<bool>()) {
        s["signal_selection"] = "best " + dig_text(sc, {"signal_selection", "max_per_window"}) + " per window by " +
                                dig_text(sc, {"signal_selection", "rank_by"});
    } else {
        s["signal_selection"] = "off";
    }

    const json* own_excl = dig(sc, {"exclude_symbols"});
    s["excluded_symbols"] = own_excl ? jtext(*own_excl) : dig_text(cfg, {"multi_asset", "exclude_symbols"});

    std::string windows = dig_text(cfg, {"validation", "target_windows"});
    const json* shift = dig(cfg, {"validation", "shift_enabled"});
    if (shift && shift->is_boolean() && shift->get<bool>()) {
        windows += " (shift " + dig_text(cfg, {"validation", "shift_signals"}) + ")";
    }
    s["rolling_windows"] = windows;
    s["news_filter"] = dig_text(cfg, {"news", "enabled"});
    s["max_signals_per_day"] = dig_text(sc, {"trading", "max_signals_per_day"});
    return s;
}

void flatten(const std::string& prefix, const json& j, std::ostringstream& out) {
    if (j.is_object()) {
        for (const auto& [key, value] : j.items()) flatten(prefix.empty() ? key : prefix + "." + key, value, out);
    } else {
        out << "  " << prefix << " = " << jtext(j) << "\n";
    }
}

std::string csv_field(const std::string& s) {
    if (s.find_first_of(",\"\r\n") == std::string::npos) return s;
    std::string out = "\"";
    for (char c : s) out += (c == '"') ? std::string("\"\"") : std::string(1, c);
    return out + "\"";
}

// Rebuilt from the run folders' own manifests every time (no CSV parsing, and a folder you delete drops out of the
// list by itself). Newest run first. Returns the manifests it found.
std::vector<json> rebuild_run_index(const fs::path& out_root) {
    std::vector<json> manifests;
    std::error_code ec;
    for (fs::directory_iterator it(out_root, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_directory(ec)) continue;
        json m = read_json_file(it->path() / "run_manifest.json");
        if (m.is_object() && m.contains("run_id")) manifests.push_back(std::move(m));
    }
    std::sort(manifests.begin(), manifests.end(), [](const json& a, const json& b) {
        return a.value("last_run", std::string()) > b.value("last_run", std::string());
    });

    static const char* kColumns[] = {"run_folder", "strategy", "broker", "account_usd", "run_id", "last_run", "first_run",
                                     "times_run", "signals_hash", "specs_hash", "execution_quality", "leverage", "lot_scaling",
                                     "signal_selection", "excluded_symbols", "rolling_windows", "news_filter",
                                     "max_signals_per_day"};
    std::ostringstream csv;
    for (std::size_t i = 0; i < std::size(kColumns); ++i) csv << (i ? "," : "") << kColumns[i];
    csv << "\n";
    for (const auto& m : manifests) {
        const json& sm = m.contains("summary") ? m["summary"] : json::object();
        csv << csv_field(m.value("folder", std::string())) << "," << csv_field(m.value("strategy", std::string())) << ","
            << csv_field(sm.contains("broker") ? jtext(sm["broker"]) : std::string()) << ","
            << csv_field(jtext(m.value("account_usd", json(0)))) << "," << m.value("run_id", std::string()) << ","
            << m.value("last_run", std::string()) << "," << m.value("first_run", std::string()) << ","
            << m.value("run_count", 1) << "," << m.value("signals_hash", std::string()) << ","
            << m.value("specs_hash", std::string());
        for (const char* col : {"execution_quality", "leverage", "lot_scaling", "signal_selection", "excluded_symbols",
                                "rolling_windows", "news_filter", "max_signals_per_day"}) {
            csv << "," << csv_field(sm.contains(col) ? jtext(sm[col]) : std::string());
        }
        csv << "\n";
    }
    try {
        write_text_atomic(out_root / "run_index.csv", csv.str());
    } catch (const std::exception& e) {
        std::cerr << "  (run_index.csv not updated: " << e.what() << " -- is it open in Excel?)\n";
    }
    return manifests;
}

std::string build_settings_text(const RunIdentity& r, const std::string& first_run, const std::string& last_run,
                                int times_run, const fs::path& out_root) {
    std::ostringstream t;
    t << "RUN SETTINGS\n============\n"
      << "Folder:   " << r.folder_name << "\n"
      << "Run id:   " << r.id << "   (a fingerprint of every setting below + the signal files' content)\n"
      << "Strategy: " << r.strategy << "\n"
      << "Broker:   " << r.broker << "   (contract specs read from specs_root/" << r.broker << "/<symbol>/specs.csv)\n"
      << "Account:  " << format_usd_commas(r.account_usd) << "\n"
      << "First run: " << first_run << "   |   Last run: " << last_run << "   |   Times run: " << times_run << "\n\n"
      << "How to read this: this folder holds ONE test. Run the same settings on the same signals again and the SAME\n"
      << "folder is reused (its results are replaced, nothing is duplicated). Change any setting below, or retrain the\n"
      << "signals, and a NEW folder with a new id is created beside it. Every run is listed in:\n  "
      << (out_root / "run_index.csv").string() << "\n\n";

    t << "SIGNAL FILES (" << r.signal_files.size() << ", fingerprint " << r.signals_hash << ")\n"
      << "-------------------------------------------------\n";
    if (r.signal_files.empty()) t << "  (none found)\n";
    for (const auto& f : r.signal_files) t << "  " << f.path << "   " << f.size << " bytes   hash " << f.hash << "\n";

    t << "\nBROKER SPECS -- " << r.broker << " (fingerprint " << r.specs_hash << ")\n"
      << "-------------------------------------------------\n";
    for (const auto& f : r.spec_files) {
        t << "  " << f.path << "   " << (f.hash == "MISSING" ? std::string("MISSING -- no spec file for this broker; the symbol is skipped")
                                                           : std::to_string(f.size) + " bytes   hash " + f.hash)
          << "\n";
    }

    t << "\nSETTINGS -- config.json\n-----------------------\n";
    flatten("", r.settings["config"], t);
    t << "\nSETTINGS -- strategies/" << r.strategy << "/config.json\n-----------------------\n";
    flatten("", r.settings["strategy_config"], t);
    t << "\n(Not part of the id: output folder paths, and the coin-flip / iceberg ON-OFF switches -- the pipeline flips\n"
      << "those itself and keeps their results in sibling trees inside this same folder.)\n";
    return t.str();
}

// Creates the run folder, writes its manifest + RUN_SETTINGS.txt, refreshes run_index.csv / latest_run.json and
// tells the user whether this exact test ran before.
void record_run(const RunIdentity& r) {
    const fs::path out_root = fs::path(get_paths().output_root);
    if (out_root.empty()) return;
    const fs::path folder = out_root / r.folder_name;
    fs::create_directories(folder);

    const json prev = read_json_file(folder / "run_manifest.json");
    const bool ran_before = prev.is_object() && prev.value("run_id", std::string()) == r.id;
    const std::string now = local_timestamp();
    const int times_run = ran_before ? prev.value("run_count", 1) + 1 : 1;
    const std::string first_run = ran_before ? prev.value("first_run", now) : now;
    const std::string prev_last = ran_before ? prev.value("last_run", std::string("an earlier date")) : std::string();

    json manifest = json::object();
    manifest["run_id"] = r.id;
    manifest["folder"] = r.folder_name;
    manifest["strategy"] = r.strategy;
    manifest["account_usd"] = r.account_usd;
    manifest["account_label"] = r.account_label;
    manifest["signals_hash"] = r.signals_hash;
    manifest["broker"] = r.broker;
    manifest["specs_hash"] = r.specs_hash;
    manifest["spec_files"] = json::array();
    for (const auto& f : r.spec_files) manifest["spec_files"].push_back({{"file", f.path}, {"hash", f.hash}});
    manifest["first_run"] = first_run;
    manifest["last_run"] = now;
    manifest["run_count"] = times_run;
    manifest["summary"] = build_summary(r.settings);
    manifest["signal_files"] = json::array();
    for (const auto& f : r.signal_files) {
        manifest["signal_files"].push_back({{"file", f.path}, {"size", f.size}, {"hash", f.hash}});
    }
    manifest["settings"] = r.settings;
    write_text_atomic(folder / "run_manifest.json", manifest.dump(2));
    write_text_atomic(folder / "RUN_SETTINGS.txt", build_settings_text(r, first_run, now, times_run, out_root));

    // strategy -> its most recent run folder, for Python scripts started by hand later (no env var then).
    json latest = read_json_file(out_root / "latest_run.json");
    if (!latest.is_object()) latest = json::object();
    latest[r.strategy] = r.folder_name;
    write_text_atomic(out_root / "latest_run.json", latest.dump(2));

    const auto all = rebuild_run_index(out_root);
    int others = 0;
    for (const auto& m : all) {
        if (m.value("strategy", std::string()) == r.strategy && m.value("run_id", std::string()) != r.id) ++others;
    }

    std::cout << "\n=============== RUN FOLDER ===============\n"
              << "  " << r.folder_name << "\n"
              << "  broker " << r.broker << " | account " << format_usd_commas(r.account_usd) << " | id " << r.id
              << " | signals " << r.signals_hash << " | specs " << r.specs_hash << "\n";
    if (ran_before) {
        std::cout << "  SAME TEST AS BEFORE: these exact settings + signals were already run (last on " << prev_last
                  << ", " << (times_run - 1) << " time(s) before).\n"
                  << "  This run REPLACES that folder's results -- no duplicate is made.\n";
    } else {
        std::cout << "  NEW TEST: these settings + signals have not been run before.\n";
    }
    if (others > 0) {
        std::cout << "  " << others << " other run(s) of " << r.strategy << " with different settings/signals exist "
                  << "(see run_index.csv).\n";
    }
    std::string missing_specs;
    for (const auto& f : r.spec_files) {
        if (f.hash == "MISSING") missing_specs += (missing_specs.empty() ? "" : ", ") + f.path.substr(0, f.path.find('/'));
    }
    if (!missing_specs.empty()) {
        std::cout << "  NOTE: broker '" << r.broker << "' has no spec file for: " << missing_specs
                  << " (any of these that the strategy trades are skipped).\n";
    }
    std::cout << "  Settings: " << (folder / "RUN_SETTINGS.txt").string() << "\n"
              << "==========================================\n"
              << std::flush;
}

std::string register_run() {
    const std::string inherited = read_env("BCK_RUN_FOLDER");
    if (!inherited.empty()) return inherited;  // a parent process already did all of this

    const RunIdentity r = compute_run_identity();
    try {
        record_run(r);
    } catch (const std::exception& e) {
        std::cerr << "Run registry: could not record this run (" << e.what() << ") -- continuing; results still go to "
                  << r.folder_name << ".\n";
    }
    export_env("BCK_RUN_FOLDER", r.folder_name);
    return r.folder_name;
}

}  // namespace

std::string format_account_label(double usd) {
    const double a = std::fabs(usd);
    double v = a;
    const char* suffix = "";
    if (a >= 1e6) {
        v = a / 1e6;
        suffix = "M";
    } else if (a >= 1e3) {
        v = a / 1e3;
        suffix = "k";
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", v);
    std::string s = buf;
    if (s.find('.') != std::string::npos) {
        while (s.back() == '0') s.pop_back();
        if (s.back() == '.') s.pop_back();
    }
    return (usd < 0 ? "-" : "") + s + suffix;
}

std::string fingerprint_text(const std::string& text) { return hex16(fnv_text(kFnvBasis, text)).substr(0, 8); }

json build_run_settings(const json& root_config, const json& strategy_config) {
    json root = strip_comments(root_config);
    if (root.contains("paths") && root["paths"].is_object()) {
        root["paths"].erase("output_root");
        root["paths"].erase("comparisons_root");
    }
    if (root.contains("coin_flip_baseline") && root["coin_flip_baseline"].is_object()) {
        root["coin_flip_baseline"].erase("enabled");
    }

    json strat = strip_comments(strategy_config);
    if (strat.contains("trading") && strat["trading"].is_object()) strat["trading"].erase("enable_iceberg");
    if (strat.contains("symbols") && strat["symbols"].is_object()) {
        for (auto& [sym, cfg] : strat["symbols"].items()) {
            if (cfg.is_object()) cfg.erase("enable_iceberg");
        }
    }
    return json{{"config", root}, {"strategy_config", strat}};
}

std::string compute_run_id(const json& settings, const std::string& data_hash) {
    return fingerprint_text(settings.dump() + "\n#data:" + data_hash);
}

std::vector<SignalFile> collect_spec_files(const std::filesystem::path& broker_specs_dir,
                                           const std::vector<std::string>& symbols) {
    std::vector<SignalFile> files;
    for (const auto& symbol : symbols) {
        SignalFile f;
        f.path = symbol + "/specs.csv";
        const fs::path p = broker_specs_dir / symbol / "specs.csv";
        std::error_code ec;
        if (fs::is_regular_file(p, ec)) {
            f.size = fs::file_size(p, ec);
            std::ifstream in(p, std::ios::binary);
            std::uint64_t h = kFnvBasis;
            std::vector<char> buf(1 << 16);
            while (in) {
                in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
                h = fnv_update(h, buf.data(), static_cast<std::size_t>(in.gcount()));
            }
            f.hash = hex16(h);
        } else {
            f.hash = "MISSING";
        }
        files.push_back(std::move(f));
    }
    std::sort(files.begin(), files.end(), [](const SignalFile& a, const SignalFile& b) { return a.path < b.path; });
    return files;
}

RunIdentity compute_run_identity() {
    RunIdentity r;
    r.strategy = get_strategy_name();
    const json& root_cfg = load_config();
    const json strat_cfg = read_json_file(fs::path(PROJECT_ROOT_DIR) / "strategies" / r.strategy / "config.json");
    r.settings = build_run_settings(root_cfg, strat_cfg);

    try {
        r.account_usd = dig(root_cfg, {"trading", "initial_capital"}) ? dig(root_cfg, {"trading", "initial_capital"})->get<double>() : 0.0;
    } catch (...) {
        r.account_usd = 0.0;
    }
    r.account_label = format_account_label(r.account_usd);

    if (strat_cfg.is_object() && strat_cfg.contains("signal_root") && strat_cfg["signal_root"].is_string()) {
        r.signal_files = collect_signal_files(fs::path(strat_cfg["signal_root"].get<std::string>()));
    }
    r.signals_hash = signals_fingerprint(r.signal_files);

    // The selected broker's contract specs (lot caps, margin, contract size ...) decide results too: fingerprint
    // them for every configured symbol, with "MISSING" for a symbol that broker has no spec file for.
    const auto paths = get_paths();
    r.broker = paths.broker;
    std::vector<std::string> symbols;
    if (const json* sy = dig(root_cfg, {"multi_asset", "symbols"}); sy && sy->is_array()) {
        for (const auto& s : *sy) {
            if (s.is_string()) symbols.push_back(s.get<std::string>());
        }
    }
    r.spec_files = collect_spec_files(fs::path(paths.specs_root) / paths.broker, symbols);
    r.specs_hash = signals_fingerprint(r.spec_files);

    r.id = compute_run_id(r.settings, r.signals_hash + "+" + r.specs_hash);
    r.folder_name = sanitize_name(r.strategy) + "_" + r.account_label + "_" + r.id;
    return r;
}

std::string get_run_folder_name() {
    static const std::string name = register_run();  // thread-safe, once per process
    return name;
}

}  // namespace core::config
