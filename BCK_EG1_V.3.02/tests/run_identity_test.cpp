// Run identity (core/config/run_identity.h): every distinct test gets its own results folder
// <strategy>_<account>_<id>, the id being a fingerprint of all settings + the signal files' content.
// What is checked, and where each expected value comes from:
//   - the hash itself against the PUBLISHED FNV-1a 64-bit test vectors ("" -> cbf29ce484222325,
//     "a" -> af63dc4c8601ec8c, "foobar" -> 85944171f73967e8), so it is not just "consistent with itself";
//   - the account label against hand-worked examples (200000 -> "200k", 1500000 -> "1.5M" ...);
//   - the id's behaviour: same settings -> same id; comments / output paths / the pipeline's own coin-flip and
//     iceberg switches must NOT change it; any real setting (root or strategy) MUST; so must the signals;
//   - signal fingerprinting on a temp folder written by this test: content change, rename, added file ->
//     different; identical rewrite and ignored junk files (desktop.ini) -> same;
//   - the real config + real signal files: the folder name has the strategy, account and 8-hex id in it, is
//     stable across calls, and the file count matches an independent directory walk.
#include <cctype>
#include <filesystem>
#include <fstream>
#include <vector>

#include "core/config/config_loader.h"
#include "core/config/run_identity.h"
#include "nlohmann/json.hpp"
#include "tests/regression_checks.h"
#include "tests/test_util.h"

namespace {

namespace fs = std::filesystem;
using nlohmann::json;

void write_bytes(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f << content;
}

bool is_hex8(const std::string& s) {
    return s.size() == 8 && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isxdigit(c) != 0; });
}

}  // namespace

int run_run_identity_regression_check() {
    using namespace core::config;
    testutil::Suite t("run_identity", "per-test results folders: strategy + account + settings/signals id (core/config)");

    // ---- the hash: published FNV-1a 64-bit vectors (first 8 hex chars of the 16) ----
    t.eq(fingerprint_text(""), std::string("cbf29ce4"), "FNV-1a of empty text (offset basis cbf29ce484222325)");
    t.eq(fingerprint_text("a"), std::string("af63dc4c"), "FNV-1a of 'a' (af63dc4c8601ec8c)");
    t.eq(fingerprint_text("foobar"), std::string("85944171"), "FNV-1a of 'foobar' (85944171f73967e8)");

    // ---- account label in the folder name ----
    t.eq(format_account_label(200000.0), std::string("200k"), "200,000 -> 200k");
    t.eq(format_account_label(250000.0), std::string("250k"), "250,000 -> 250k");
    t.eq(format_account_label(10000.0), std::string("10k"), "10,000 -> 10k");
    t.eq(format_account_label(12500.0), std::string("12.5k"), "12,500 -> 12.5k");
    t.eq(format_account_label(1500000.0), std::string("1.5M"), "1,500,000 -> 1.5M");
    t.eq(format_account_label(1000000.0), std::string("1M"), "1,000,000 -> 1M");
    t.eq(format_account_label(1250000.0), std::string("1.25M"), "1,250,000 -> 1.25M");
    t.eq(format_account_label(950.0), std::string("950"), "950 -> 950 (no suffix, no stray .00)");

    // ---- settings -> id ----
    const json root = json::parse(R"({
        "_comment": "doc", "strategy_name": "S1",
        "paths": {"output_root": "C:/out", "comparisons_root": "C:/cmp", "broker": "Dukascopy", "_comment_broker": "x"},
        "trading": {"initial_capital": 200000.0, "leverage": 10.0},
        "coin_flip_baseline": {"enabled": false, "seed": 42},
        "lot_scaling": {"enabled": true, "scale_step_pct": 10.0, "scale_increase_pct": 40.0}
    })");
    const json strat = json::parse(R"({
        "_comment": "doc", "signal_root": "C:/sig",
        "trading": {"enable_iceberg": false, "iceberg_num_orders": 4, "max_signals_per_day": 8},
        "exclude_symbols": "US500",
        "symbols": {"US30": {"lot_size": 5.0, "enable_iceberg": true}, "BTCUSD": {"lot_size": 1.0}}
    })");
    const auto id_of = [](const json& r, const json& s, const std::string& sig = "abc12345") {
        return compute_run_id(build_run_settings(r, s), sig);
    };
    const std::string base_id = id_of(root, strat);
    t.check(is_hex8(base_id), "the id is 8 hex characters");
    t.eq(id_of(root, strat), base_id, "same settings + same signals -> same id (rerun reuses the folder)");

    const json settings = build_run_settings(root, strat);
    t.check(!settings["config"].contains("_comment") && !settings["config"]["paths"].contains("_comment_broker"),
            "_comment keys are stripped at every depth");
    t.check(!settings["config"]["paths"].contains("output_root") && !settings["config"]["paths"].contains("comparisons_root"),
            "output folder paths are not part of the settings");
    t.check(!settings["config"]["coin_flip_baseline"].contains("enabled") && settings["config"]["coin_flip_baseline"].contains("seed"),
            "coin_flip_baseline.enabled is left out, its seed is kept");
    t.check(!settings["strategy_config"]["trading"].contains("enable_iceberg") &&
                settings["strategy_config"]["trading"].contains("iceberg_num_orders"),
            "trading.enable_iceberg is left out, iceberg_num_orders is kept");
    t.check(!settings["strategy_config"]["symbols"]["US30"].contains("enable_iceberg") &&
                settings["strategy_config"]["symbols"]["US30"].contains("lot_size"),
            "a per-symbol enable_iceberg is left out, its lot_size is kept");

    // must NOT change the id
    json r2 = root;
    r2["_comment"] = "a completely different comment";
    r2["paths"]["output_root"] = "D:/elsewhere";
    r2["coin_flip_baseline"]["enabled"] = true;
    json s2 = strat;
    s2["trading"]["enable_iceberg"] = true;
    s2["symbols"]["US30"]["enable_iceberg"] = false;
    s2["_comment"] = "edited";
    t.eq(id_of(r2, s2), base_id, "comments, output paths and the pipeline's coin-flip/iceberg switches do not change the id");
    t.eq(id_of(json::parse(R"({"b":1,"a":2})"), strat), id_of(json::parse(R"({"a":2,"b":1})"), strat),
         "key order in the file does not matter");

    // MUST change the id
    json r3 = root;
    r3["lot_scaling"]["scale_increase_pct"] = 41.0;
    t.check(id_of(r3, strat) != base_id, "a root setting (lot scaling increase 40 -> 41) changes the id");
    json r4 = root;
    r4["trading"]["initial_capital"] = 250000.0;
    t.check(id_of(r4, strat) != base_id, "the account size changes the id");
    json r5 = root;
    r5["coin_flip_baseline"]["seed"] = 43;
    t.check(id_of(r5, strat) != base_id, "the coin-flip seed changes the id");
    json s3 = strat;
    s3["symbols"]["BTCUSD"]["lot_size"] = 2.0;
    t.check(id_of(root, s3) != base_id, "a strategy setting (BTCUSD lot size) changes the id");
    json s4 = strat;
    s4["exclude_symbols"] = "US500, WTI";
    t.check(id_of(root, s4) != base_id, "the strategy's exclusion list changes the id");
    t.check(id_of(root, strat, "abc12346") != base_id, "different signals fingerprint -> different id");

    // ---- signal fingerprinting on a temp folder ----
    const fs::path dir = fs::temp_directory_path() / "bck_run_identity_test";
    std::error_code ec;
    fs::remove_all(dir, ec);
    write_bytes(dir / "US30" / "US30.parquet", "signal-bytes-1");
    write_bytes(dir / "XAUUSD" / "XAUUSD.parquet", "signal-bytes-2");
    const auto f1 = collect_signal_files(dir);
    const std::string h1 = signals_fingerprint(f1);
    t.eq(f1.size(), static_cast<std::size_t>(2), "both signal files found (recursive)");
    t.eq(f1[0].path, std::string("US30/US30.parquet"), "paths are relative with '/' and sorted");
    t.check(f1[0].hash.size() == 16 && f1[0].size == 14, "per-file hash is 16 hex chars and size is the byte count");    t.eq(signals_fingerprint(collect_signal_files(dir)), h1, "unchanged folder -> same fingerprint");

    write_bytes(dir / "US30" / "US30.parquet", "signal-bytes-1");  // rewritten with identical content (new modified time)
    t.eq(signals_fingerprint(collect_signal_files(dir)), h1, "identical content rewritten -> same fingerprint (dates are not used)");
    write_bytes(dir / "desktop.ini", "junk");
    write_bytes(dir / "~$lock.parquet", "junk");
    t.eq(signals_fingerprint(collect_signal_files(dir)), h1, "desktop.ini / ~$ temp files are ignored");

    write_bytes(dir / "US30" / "US30.parquet", "signal-bytes-X");  // one byte different
    const std::string h_changed = signals_fingerprint(collect_signal_files(dir));
    t.check(h_changed != h1, "one changed byte -> different fingerprint (retrained signals get a new id)");
    write_bytes(dir / "US30" / "US30.parquet", "signal-bytes-1");
    write_bytes(dir / "WTI" / "WTI.parquet", "signal-bytes-3");
    t.check(signals_fingerprint(collect_signal_files(dir)) != h1, "an added signal file -> different fingerprint");
    fs::remove(dir / "WTI" / "WTI.parquet", ec);
    fs::rename(dir / "XAUUSD" / "XAUUSD.parquet", dir / "XAUUSD" / "XAU.parquet", ec);
    t.check(signals_fingerprint(collect_signal_files(dir)) != h1, "a renamed signal file -> different fingerprint");
    t.eq(signals_fingerprint({}), std::string("none"), "no signal files -> 'none'");
    t.check(collect_signal_files(dir / "does_not_exist").empty(), "a missing signal folder gives no files, no exception");
    fs::remove_all(dir, ec);

    // ---- per-broker results folder: <parent>/<broker>, the configured root's own broker component is replaced ----
    const std::vector<std::string> brokers = {"Dukascopy", "FTMO", "IC Markets"};
    const std::string base = "C:\\R\\Backtest Results";
    t.eq(resolve_output_root(base + "\\Dukascopy", "Dukascopy", brokers), base + "\\Dukascopy",
         "shipped root ending in the selected broker is left exactly as is");
    t.eq(resolve_output_root(base + "\\Dukascopy", "IC Markets", brokers), base + "\\IC Markets",
         "root ending in another broker -> that component is swapped for the selected broker");
    t.eq(resolve_output_root(base, "FTMO", brokers), base + "\\FTMO", "root with no broker component -> broker appended");
    t.eq(resolve_output_root(base + "\\Dukascopy\\", "FTMO", brokers), base + "\\FTMO", "trailing separator is handled");
    t.eq(resolve_output_root(base + "\\dukascopy", "FTMO", brokers), base + "\\FTMO", "broker folder name match is case-insensitive");
    t.eq(resolve_output_root("C:\\R\\Dukascopy Results", "FTMO", brokers), std::string("C:\\R\\Dukascopy Results\\FTMO"),
         "a folder that merely STARTS with a broker name is not mistaken for one");
    t.eq(resolve_output_root(base + "\\Dukascopy", "", brokers), base + "\\Dukascopy", "no broker selected -> root unchanged");
    t.eq(resolve_output_root("", "FTMO", brokers), std::string(), "no root -> stays empty");

    // ---- broker spec files: hash per symbol, MISSING when the broker lacks it ----
    const fs::path sdir = fs::temp_directory_path() / "bck_run_identity_specs";
    fs::remove_all(sdir, ec);
    write_bytes(sdir / "US30" / "specs.csv", "specs-us30");
    write_bytes(sdir / "XAUUSD" / "specs.csv", "specs-xau");
    const auto sp1 = collect_spec_files(sdir, {"XAUUSD", "WTI", "US30"});
    t.eq(sp1.size(), static_cast<std::size_t>(3), "one entry per configured symbol");
    t.eq(sp1[0].path, std::string("US30/specs.csv"), "entries are sorted by path");
    t.eq(sp1[2].path, std::string("XAUUSD/specs.csv"), "entries are sorted by path (last)");
    t.eq(sp1[1].path, std::string("WTI/specs.csv"), "a symbol with no spec file still gets an entry ...");
    t.eq(sp1[1].hash, std::string("MISSING"), "... marked MISSING");
    t.check(sp1[0].hash.size() == 16 && sp1[0].size == 10, "an existing spec file has a 16-hex hash and its byte size");
    const std::string sp_h1 = signals_fingerprint(sp1);
    write_bytes(sdir / "US30" / "specs.csv", "specs-us30-EDITED");
    t.check(signals_fingerprint(collect_spec_files(sdir, {"XAUUSD", "WTI", "US30"})) != sp_h1,
            "editing a specs.csv changes the specs fingerprint (and so the run id)");
    write_bytes(sdir / "US30" / "specs.csv", "specs-us30");
    t.eq(signals_fingerprint(collect_spec_files(sdir, {"XAUUSD", "WTI", "US30"})), sp_h1, "restoring it restores the fingerprint");
    write_bytes(sdir / "WTI" / "specs.csv", "specs-wti");
    t.check(signals_fingerprint(collect_spec_files(sdir, {"XAUUSD", "WTI", "US30"})) != sp_h1,
            "adding the missing broker spec file changes the fingerprint (WTI starts trading -> new run id)");
    fs::remove_all(sdir, ec);

    // ---- the real config + real signal files (no side effects: compute_run_identity only reads) ----
    const RunIdentity a = compute_run_identity();
    const RunIdentity b = compute_run_identity();
    t.eq(a.id, b.id, "the real identity is stable across two calls");
    t.eq(a.folder_name, a.strategy + "_" + a.account_label + "_" + a.id, "folder = <strategy>_<account>_<id>");
    t.check(is_hex8(a.id), "the real id is 8 hex characters");
    t.eq(a.strategy, get_strategy_name(), "the identity is for the active strategy");
    t.near(a.account_usd, get_trading_params().value("initial_capital", -1.0), 0.0, "account size is config's trading.initial_capital");
    t.eq(a.account_label, format_account_label(a.account_usd), "account label matches the formatter");

    std::ifstream strategy_cfg_file(std::string(PROJECT_ROOT_DIR) + "/strategies/" + a.strategy + "/config.json");
    json strategy_cfg;
    strategy_cfg_file >> strategy_cfg;
    std::size_t walked = 0;
    for (const auto& e : fs::recursive_directory_iterator(strategy_cfg.at("signal_root").get<std::string>())) {
        const std::string n = e.path().filename().string();
        if (e.is_regular_file() && n != "desktop.ini" && n != "Thumbs.db" && n != ".DS_Store" && n.rfind("~$", 0) != 0) ++walked;
    }
    t.eq(a.signal_files.size(), walked, "signal file count matches an independent directory walk");
    t.check(a.signals_hash != "none" && is_hex8(a.signals_hash), "the real signals produce a fingerprint");

    const auto real_paths = get_paths();
    t.eq(a.broker, real_paths.broker, "the identity is for the selected broker");
    t.check(!a.broker.empty() && a.spec_files.size() == get_multi_asset_params().at("symbols").size(),
            "one spec entry per configured symbol");
    bool spec_flags_match_disk = true;
    for (const auto& f : a.spec_files) {
        const bool exists = fs::exists(fs::path(real_paths.specs_root) / real_paths.broker / f.path);
        spec_flags_match_disk = spec_flags_match_disk && (exists == (f.hash != "MISSING"));
    }
    t.check(spec_flags_match_disk, "MISSING is set exactly for the spec files that are not on disk (independent exists() check)");
    t.check(real_paths.output_root.size() >= a.broker.size() &&
                fs::path(real_paths.output_root).filename().string() == a.broker,
            "the resolved results root ends in the selected broker's name");

    return t.finish();
}
