#include "core/rolling/rolling_pipeline.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <future>
#include <iostream>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "core/config/config_loader.h"
#include "core/data/data_loader.h"
#include "core/news/holiday_module.h"
#include "core/news/news_module.h"
#include "core/platform/parallel_jobs.h"
#include "core/strategy/active_strategy.h"
#include "core/reporting/chart_trigger.h"
#include "core/reporting/trade_csv_writer.h"
#include "core/rolling/rolling_output.h"
#include "core/rolling/rolling_windows.h"
#include "core/simulation/engine.h"

namespace core::rolling {

namespace {

// "YYYY-MM-DD", matching Python's date.isoformat() in window.json / tag columns.
std::string to_iso_date(std::chrono::year_month_day date) {
    std::ostringstream out;
    out << std::setfill('0') << std::setw(4) << static_cast<int>(date.year()) << '-' << std::setw(2)
        << static_cast<unsigned>(date.month()) << '-' << std::setw(2) << static_cast<unsigned>(date.day());
    return out.str();
}

// Python's _stitch_tagged_files(): windows are appended in window_id order, so
// concatenating as each one finishes gives the same file.
void append_window(core::data::Table& accumulator, core::data::Table window_table) {
    if (window_table.rows.empty()) return;
    if (accumulator.columns.empty()) {
        accumulator.columns = std::move(window_table.columns);
    }
    for (auto& row : window_table.rows) {
        accumulator.rows.push_back(std::move(row));
    }
}

// With validation.shift_signals set, consecutive windows overlap, so the same
// signal is simulated in several windows and a plain concatenation would count
// that trade once per window in the combined files (and every metric, chart and
// Monte Carlo run built from them). Keep the copy from the FIRST (earliest)
// window that produced a trade and drop later windows' copies. Per-window files
// are left untouched (overlap is inherent there). Only runs when a shift is
// configured, so shift-less runs stay byte-identical to before. A trade is
// identified by symbol + date + entry_time + direction; two trades sharing all
// four inside the SAME window are both kept.
void drop_cross_window_duplicates_if_shifted(core::data::Table& table, const std::string& what) {
    if (!resolve_shift_signals(core::config::get_validation_params()).has_value()) return;

    const size_t dropped = core::rolling::drop_cross_window_duplicates(table);
    if (dropped > 0) {
        std::cout << "  shift_signals: dropped " << dropped << " duplicate trade(s) from overlapping windows in the "
                  << what << " combined file (kept each trade's earliest window).\n";
    }
}

void run_backtest_phase(const std::string& symbol, const std::vector<BacktestWindow>& windows,
                         std::vector<ManifestRow>& manifest) {
    if (windows.empty()) {
        std::cout << symbol << ": no rolling backtest windows.\n";
        return;
    }

    const int cores = core::config::get_rolling_validation_cores();
    std::cout << "\n=== " << symbol << " | Phase 1/2: Backtest (" << windows.size() << " windows";
    if (cores > 1 && windows.size() > 1) std::cout << ", up to " << cores << " in parallel";
    std::cout << ") ===\n";

    // Slot per window: filled by whichever worker takes it, read back in order.
    std::vector<WindowSummaryRow> summary(windows.size());
    std::vector<ManifestRow> rows(windows.size());
    std::vector<core::data::Table> tagged(windows.size());

    core::platform::run_jobs_parallel(windows.size(), cores, [&](size_t i) {
        const auto& w = windows[i];
        core::platform::log_line("  ▶ window " + std::to_string(w.window_id + 1) + ": loading ticks + simulating " +
                 std::to_string(w.signal_days) + " signals...\n");

        core::simulation::BacktestOptions options;
        options.tick_start_date = w.signal_start;
        options.tick_end_date = w.signal_end;
        options.verbose = false;
        const auto result = core::simulation::run_backtest(symbol, options);

        const auto win_dir = backtest_window_dir(symbol, w.window_id);
        write_window_meta(win_dir, {
                                        {"window_id", std::to_string(w.window_id)},
                                        {"signal_start", to_iso_date(w.signal_start)},
                                        {"signal_end", to_iso_date(w.signal_end)},
                                        {"calendar_start", to_iso_date(w.calendar_start)},
                                        {"calendar_end", to_iso_date(w.calendar_end)},
                                        {"signal_days", std::to_string(w.signal_days)},
                                    });
        const auto win_csv = csv_dir(win_dir);
        core::reporting::write_backtest_csv(result, win_csv);
        const std::vector<std::pair<std::string, std::string>> tags = {
            {"calendar_start", to_iso_date(w.calendar_start)},
            {"calendar_end", to_iso_date(w.calendar_end)},
            {"signal_days", std::to_string(w.signal_days)}};
        core::reporting::write_tagged_trades_csv(result, symbol, w.window_id, w.signal_start, w.signal_end, tags,
                                                  win_csv);
        if (!result.trades.empty()) {
            tagged[i] = core::reporting::build_tagged_trades_table(result, symbol, w.window_id, w.signal_start,
                                                                    w.signal_end, tags);
        }
        summary[i] = make_summary_row(symbol, w.window_id, w.signal_start, w.signal_end, "full", result);
        rows[i] = ManifestRow{symbol,          "backtest",     w.window_id, "full", w.signal_start, w.signal_end,
                              "completed",     static_cast<int>(result.trades.size())};

        core::platform::log_line("  ✓ window " + std::to_string(w.window_id + 1) + ": done -- " +
                 std::to_string(result.trades.size()) + " trades\n");
    });

    core::data::Table all_windows;
    for (auto& t : tagged) append_window(all_windows, std::move(t));
    for (auto& r : rows) manifest.push_back(std::move(r));

    write_summary_by_window(summary, backtest_phase_dir(symbol));
    drop_cross_window_duplicates_if_shifted(all_windows, "backtest");
    core::reporting::write_combined_trades_csv(all_windows, csv_dir(backtest_combined_dir(symbol)));
}

void run_walk_forward_phase(const std::string& symbol, const std::vector<WalkForwardWindow>& windows,
                             std::vector<ManifestRow>& manifest) {
    if (windows.empty()) {
        std::cout << symbol << ": no walk-forward windows.\n";
        return;
    }

    const int cores = core::config::get_rolling_validation_cores();
    std::cout << "\n=== " << symbol << " | Phase 2/2: Walk-Forward (" << windows.size() << " windows";
    if (cores > 1 && windows.size() > 1) std::cout << ", up to " << cores << " in parallel";
    std::cout << ") ===\n";

    // Two summary/manifest rows per window (in-sample then out-of-sample);
    // kept in per-window slots so the flattened order matches a serial run.
    std::vector<std::array<WindowSummaryRow, 2>> summary(windows.size());
    std::vector<std::array<ManifestRow, 2>> rows(windows.size());
    std::vector<core::data::Table> is_tagged(windows.size());
    std::vector<core::data::Table> oos_tagged(windows.size());

    core::platform::run_jobs_parallel(windows.size(), cores, [&](size_t i) {
        const auto& w = windows[i];
        core::platform::log_line("  ▶ window " + std::to_string(w.window_id + 1) +
                 ": loading ticks + simulating in-sample...\n");

        core::simulation::BacktestOptions is_options;
        is_options.tick_start_date = w.train_start;
        is_options.tick_end_date = w.train_end;
        is_options.verbose = false;
        const auto is_result = core::simulation::run_backtest(symbol, is_options);
        const std::string mode = w.anchored ? "anchored" : "rolling";
        write_window_meta(wf_window_dir(symbol, w.window_id),
                           {
                               {"window_id", std::to_string(w.window_id)},
                               {"mode", mode},
                               {"train_start", to_iso_date(w.train_start)},
                               {"train_end", to_iso_date(w.train_end)},
                               {"test_start", to_iso_date(w.test_start)},
                               {"test_end", to_iso_date(w.test_end)},
                               {"train_signal_days", std::to_string(w.train_signal_days)},
                               {"test_signal_days", std::to_string(w.test_signal_days)},
                           });

        const auto is_csv = csv_dir(wf_window_is_dir(symbol, w.window_id));
        core::reporting::write_backtest_csv(is_result, is_csv);
        const std::vector<std::pair<std::string, std::string>> is_tags = {
            {"period", "in_sample"}, {"anchored", w.anchored ? "True" : "False"}};
        core::reporting::write_tagged_trades_csv(is_result, symbol, w.window_id, w.train_start, w.train_end, is_tags,
                                                  is_csv);
        if (!is_result.trades.empty()) {
            is_tagged[i] = core::reporting::build_tagged_trades_table(is_result, symbol, w.window_id, w.train_start,
                                                                       w.train_end, is_tags);
        }
        summary[i][0] = make_summary_row(symbol, w.window_id, w.train_start, w.train_end, "in_sample", is_result);
        rows[i][0] = ManifestRow{symbol,      "walk_forward", w.window_id, "in_sample", w.train_start, w.train_end,
                                 "completed", static_cast<int>(is_result.trades.size())};

        core::platform::log_line("  ▶ window " + std::to_string(w.window_id + 1) + ": simulating out-of-sample...\n");

        core::simulation::BacktestOptions oos_options;
        oos_options.tick_start_date = w.test_start;
        oos_options.tick_end_date = w.test_end;
        oos_options.verbose = false;
        const auto oos_result = core::simulation::run_backtest(symbol, oos_options);
        const auto oos_csv = csv_dir(wf_window_oos_dir(symbol, w.window_id));
        core::reporting::write_backtest_csv_out_of_sample(oos_result, symbol, w.test_start, w.test_end, oos_csv);
        const std::vector<std::pair<std::string, std::string>> oos_tags = {
            {"period", "out_of_sample"},
            {"anchored", w.anchored ? "True" : "False"},
            {"is_start", to_iso_date(w.train_start)},
            {"is_end", to_iso_date(w.train_end)}};
        core::reporting::write_tagged_trades_csv(oos_result, symbol, w.window_id, w.test_start, w.test_end, oos_tags,
                                                  oos_csv);
        if (!oos_result.trades.empty()) {
            oos_tagged[i] = core::reporting::build_tagged_trades_table(oos_result, symbol, w.window_id, w.test_start,
                                                                        w.test_end, oos_tags);
        }
        summary[i][1] =
            make_summary_row(symbol, w.window_id, w.test_start, w.test_end, "out_of_sample", oos_result);
        rows[i][1] = ManifestRow{symbol,      "walk_forward",  w.window_id, "out_of_sample", w.test_start, w.test_end,
                                 "completed", static_cast<int>(oos_result.trades.size())};

        core::platform::log_line("  ✓ window " + std::to_string(w.window_id + 1) + ": done -- IS " +
                 std::to_string(is_result.trades.size()) + " trades, OOS " +
                 std::to_string(oos_result.trades.size()) + " trades\n");
    });

    std::vector<WindowSummaryRow> flat_summary;
    flat_summary.reserve(windows.size() * 2);
    core::data::Table all_is_windows;
    core::data::Table all_oos_windows;
    for (size_t i = 0; i < windows.size(); ++i) {
        flat_summary.push_back(std::move(summary[i][0]));
        flat_summary.push_back(std::move(summary[i][1]));
        manifest.push_back(std::move(rows[i][0]));
        manifest.push_back(std::move(rows[i][1]));
        append_window(all_is_windows, std::move(is_tagged[i]));
        append_window(all_oos_windows, std::move(oos_tagged[i]));
    }

    write_summary_by_window(flat_summary, walk_forward_phase_dir(symbol));
    drop_cross_window_duplicates_if_shifted(all_is_windows, "walk-forward in-sample");
    drop_cross_window_duplicates_if_shifted(all_oos_windows, "walk-forward out-of-sample");
    core::reporting::write_combined_trades_csv(all_is_windows, csv_dir(wf_combined_is_dir(symbol)));
    core::reporting::write_combined_trades_csv(all_oos_windows, csv_dir(wf_combined_oos_dir(symbol)));
}

}  // namespace

std::filesystem::path run_rolling_validation_symbol(const std::string& symbol) {
    const auto& validation_params = core::config::get_validation_params();
    const auto root = rolling_root(symbol);

    std::cout << "\n" << std::string(60, '=') << "\nRolling validation: " << symbol << "\n"
              << std::string(60, '=') << "\n";

    const auto bt_windows = backtest_windows_for_symbol(symbol, validation_params);
    const auto wf_windows = walk_forward_windows_for_symbol(symbol, validation_params);
    const auto sizes = resolved_window_sizes(symbol, validation_params);

    std::cout << "Planned: " << sizes.total_signals << " signals, " << bt_windows.size() << " backtest + "
              << wf_windows.size() << " walk-forward windows, chunks " << sizes.window_min << "-"
              << sizes.window_max << ", WF " << (sizes.backtest_ratio * 100.0) << "% IS / "
              << (sizes.walk_forward_ratio * 100.0) << "% OOS per chunk\n";
    if (sizes.shift_requested > 0) {
        std::cout << "Window shift: each window starts " << sizes.shift_effective
                  << " signal(s) after the previous one (window length " << sizes.window_unit << ")";
        if (sizes.shift_effective != sizes.shift_requested) {
            std::cout << " -- shift_signals=" << sizes.shift_requested << " capped to the window length";
        }
        std::cout << "\n";
    }

    // Must happen before any window thread starts — see prewarm_shared_caches.
    core::platform::prewarm_shared_caches({symbol});

    std::vector<ManifestRow> manifest;
    run_backtest_phase(symbol, bt_windows, manifest);
    run_walk_forward_phase(symbol, wf_windows, manifest);
    write_run_manifest(symbol, manifest);

    // Every chart and overview in one python process, now that both phases'
    // CSVs are on disk (see generate_rolling_reports).
    core::reporting::generate_rolling_reports(root, symbol);

    std::cout << "\nRolling validation complete for " << symbol << ".\n";
    std::cout << "  Root:         " << root.string() << "\n";
    std::cout << "  Backtest:     " << (root / "01_backtest").string() << "\n";
    std::cout << "  Walk-forward: " << (root / "02_walk_forward").string() << "\n";
    std::cout << "  Manifest:     " << (root / "run_manifest.csv").string() << "\n";
    return root;
}

namespace {

// One window index's jobs across all symbols with a window there — matches
// Python's _portfolio_jobs(): a symbol whose own schedule ran out just
// stops contributing to later window indices (jobs/meta shrink, never error).
// meta is a vector, not a map, to preserve `symbols`' original order exactly
// like Python's dict (insertion-ordered) — the first entry is used as a
// "reference" window later, so iteration order matters for parity, not just
// row order in the output.
template <typename WindowT>
std::pair<std::vector<core::simulation::PortfolioSymbolJob>, std::vector<std::pair<std::string, WindowT>>>
portfolio_jobs_for_window(const std::unordered_map<std::string, std::vector<WindowT>>& schedules,
                          const std::vector<std::string>& symbols, int wid, bool use_test_bounds) {
    std::vector<core::simulation::PortfolioSymbolJob> jobs;
    std::vector<std::pair<std::string, WindowT>> meta;
    for (const auto& sym : symbols) {
        const auto& wins = schedules.at(sym);
        if (wid >= static_cast<int>(wins.size())) continue;
        const auto& w = wins[wid];
        meta.emplace_back(sym, w);

        core::simulation::PortfolioSymbolJob job;
        job.symbol = sym;
        if constexpr (std::is_same_v<WindowT, BacktestWindow>) {
            job.tick_start_date = w.signal_start;
            job.tick_end_date = w.signal_end;
        } else {
            job.tick_start_date = use_test_bounds ? w.test_start : w.train_start;
            job.tick_end_date = use_test_bounds ? w.test_end : w.train_end;
        }
        jobs.push_back(job);
    }
    return {jobs, meta};
}

}  // namespace

std::filesystem::path run_rolling_validation_portfolio(const std::vector<std::string>& symbols,
                                                        const std::string& label) {
    const auto& validation_params = core::config::get_validation_params();
    const auto root = rolling_root(label);

    std::unordered_map<std::string, std::vector<BacktestWindow>> bt_schedules;
    std::unordered_map<std::string, std::vector<WalkForwardWindow>> wf_schedules;
    for (const auto& sym : symbols) {
        bt_schedules[sym] = backtest_windows_for_symbol(sym, validation_params);
        wf_schedules[sym] = walk_forward_windows_for_symbol(sym, validation_params);
    }

    int max_bt = 0, max_wf = 0;
    for (const auto& sym : symbols) {
        max_bt = std::max(max_bt, static_cast<int>(bt_schedules[sym].size()));
        max_wf = std::max(max_wf, static_cast<int>(wf_schedules[sym].size()));
    }

    std::cout << "\n" << std::string(60, '=') << "\nPortfolio rolling validation (" << label << "): ";
    for (size_t i = 0; i < symbols.size(); ++i) std::cout << (i ? ", " : "") << symbols[i];
    std::cout << "\n" << std::string(60, '=') << "\n";
    std::cout << "Planned: up to " << max_bt << " backtest + " << max_wf << " walk-forward windows\n";
    if (const auto shift = resolve_shift_signals(validation_params); shift.has_value()) {
        std::cout << "Window shift: each window starts " << *shift
                  << " signal(s) after the previous one (capped to each symbol's window length)\n";
    }

    // Must happen before any window thread starts — see prewarm_shared_caches.
    core::platform::prewarm_shared_caches(symbols);

    std::vector<ManifestRow> manifest;

    if (max_bt > 0) {
        const int cores = core::config::get_rolling_validation_cores();
        std::cout << "\n=== Phase 1/2: Backtest (" << max_bt << " windows";
        if (cores > 1 && max_bt > 1) std::cout << ", up to " << cores << " in parallel";
        std::cout << ") ===\n";

        // Per-window slots: a window whose jobs are empty simply leaves its slot
        // untouched, so flattening in wid order reproduces the serial output.
        std::vector<std::vector<WindowSummaryRow>> summary_slots(max_bt);
        std::vector<std::vector<ManifestRow>> manifest_slots(max_bt);
        std::vector<core::data::Table> tagged_slots(max_bt);

        core::platform::run_jobs_parallel(static_cast<size_t>(max_bt), cores, [&](size_t idx) {
            const int wid = static_cast<int>(idx);
            auto [jobs, meta] = portfolio_jobs_for_window(bt_schedules, symbols, wid, /*use_test_bounds=*/false);
            if (jobs.empty()) return;
            core::platform::log_line("  ▶ window " + std::to_string(wid + 1) +
                     ": loading ticks + simulating portfolio...\n");

            core::simulation::PortfolioBacktestOptions options;
            options.verbose = false;
            const auto result = core::simulation::run_portfolio_backtest(jobs, options);

            const auto& bt_ref = meta.front().second;
            const auto win_dir = backtest_window_dir(label, wid);
            {
                std::vector<std::pair<std::string, std::string>> meta_fields = {
                    {"window_id", std::to_string(wid)}};
                std::string symbol_list;
                for (const auto& [sym, _] : meta) symbol_list += (symbol_list.empty() ? "" : ", ") + sym;
                meta_fields.push_back({"symbols", symbol_list});
                meta_fields.push_back({"signal_start", to_iso_date(bt_ref.signal_start)});
                meta_fields.push_back({"signal_end", to_iso_date(bt_ref.signal_end)});
                write_window_meta(win_dir, meta_fields);
            }
            const auto win_csv = csv_dir(win_dir);
            core::reporting::write_portfolio_backtest_csv(result, win_csv);
            const std::vector<std::pair<std::string, std::string>> bt_tags = {
                {"portfolio", "True"}, {"portfolio_window", std::to_string(wid)}};
            core::reporting::write_tagged_portfolio_trades_csv(result, label, wid, bt_ref.signal_start,
                                                                bt_ref.signal_end, bt_tags, win_csv);
            if (!result.trades.empty()) {
                tagged_slots[idx] = core::reporting::build_tagged_portfolio_trades_table(
                    result, label, wid, bt_ref.signal_start, bt_ref.signal_end, bt_tags);
            }

            for (const auto& [sym, w] : meta) {
                summary_slots[idx].push_back(
                    make_symbol_slice_summary_row(sym, wid, w.signal_start, w.signal_end, "full", result.trades));
                int sym_trade_count = 0;
                for (const auto& t : result.trades) sym_trade_count += (t.fill.symbol == sym) ? 1 : 0;
                manifest_slots[idx].push_back(
                    {sym, "backtest", wid, "full", w.signal_start, w.signal_end, "completed", sym_trade_count});
            }
            if (symbols.size() > 1) {
                const auto& ref = meta.front().second;
                summary_slots[idx].push_back(
                    make_portfolio_summary_row(label, wid, ref.signal_start, ref.signal_end, "full", result));
            }
            core::platform::log_line("  ✓ window " + std::to_string(wid + 1) + ": done -- " +
                     std::to_string(result.trades.size()) + " trades\n");
        });

        std::vector<WindowSummaryRow> summary;
        core::data::Table all_bt_windows;
        for (int wid = 0; wid < max_bt; ++wid) {
            for (auto& r : summary_slots[wid]) summary.push_back(std::move(r));
            for (auto& r : manifest_slots[wid]) manifest.push_back(std::move(r));
            append_window(all_bt_windows, std::move(tagged_slots[wid]));
        }

        write_summary_by_window(summary, backtest_phase_dir(label));
        drop_cross_window_duplicates_if_shifted(all_bt_windows, "backtest");
        core::reporting::write_combined_trades_csv(all_bt_windows, csv_dir(backtest_combined_dir(label)));
    } else {
        std::cout << label << ": no rolling backtest windows.\n";
    }

    if (max_wf > 0) {
        const int wf_cores = core::config::get_rolling_validation_cores();
        std::cout << "\n=== Phase 2/2: Walk-Forward (" << max_wf << " windows";
        if (wf_cores > 1 && max_wf > 1) std::cout << ", up to " << wf_cores << " in parallel";
        std::cout << ") ===\n";

        std::vector<std::vector<WindowSummaryRow>> summary_slots(max_wf);
        std::vector<std::vector<ManifestRow>> manifest_slots(max_wf);
        std::vector<core::data::Table> tagged_slots(max_wf);

        core::platform::run_jobs_parallel(static_cast<size_t>(max_wf), wf_cores, [&](size_t idx) {
            const int wid = static_cast<int>(idx);
            auto [jobs, meta] = portfolio_jobs_for_window(wf_schedules, symbols, wid, /*use_test_bounds=*/true);
            if (jobs.empty()) return;
            core::platform::log_line("  \xE2\x96\xB6 window " + std::to_string(wid + 1) +
                     ": loading ticks + simulating portfolio OOS...\n");

            core::simulation::PortfolioBacktestOptions options;
            options.verbose = false;
            const auto result = core::simulation::run_portfolio_backtest(jobs, options);

            const auto& ref = meta.front().second;
            {
                std::vector<std::pair<std::string, std::string>> meta_fields = {
                    {"window_id", std::to_string(wid)},
                    {"mode", ref.anchored ? "anchored" : "rolling"}};
                std::string symbol_list;
                for (const auto& [sym, _] : meta) symbol_list += (symbol_list.empty() ? "" : ", ") + sym;
                meta_fields.push_back({"symbols", symbol_list});
                meta_fields.push_back({"train_start", to_iso_date(ref.train_start)});
                meta_fields.push_back({"train_end", to_iso_date(ref.train_end)});
                meta_fields.push_back({"test_start", to_iso_date(ref.test_start)});
                meta_fields.push_back({"test_end", to_iso_date(ref.test_end)});
                write_window_meta(wf_window_dir(label, wid), meta_fields);
            }
            const auto oos_csv = csv_dir(wf_window_oos_dir(label, wid));
            core::reporting::write_portfolio_backtest_csv_out_of_sample(result, label, ref.test_start, ref.test_end,
                                                                          oos_csv);
            const std::vector<std::pair<std::string, std::string>> oos_tags = {
                {"period", "out_of_sample"},
                {"portfolio", "True"},
                {"portfolio_window", std::to_string(wid)},
                {"anchored", ref.anchored ? "True" : "False"},
                {"is_start", to_iso_date(ref.train_start)},
                {"is_end", to_iso_date(ref.train_end)}};
            core::reporting::write_tagged_portfolio_trades_csv(result, label, wid, ref.test_start, ref.test_end,
                                                                oos_tags, oos_csv);
            if (!result.trades.empty()) {
                tagged_slots[idx] = core::reporting::build_tagged_portfolio_trades_table(
                    result, label, wid, ref.test_start, ref.test_end, oos_tags);
            }

            for (const auto& [sym, w] : meta) {
                summary_slots[idx].push_back(
                    make_symbol_slice_summary_row(sym, wid, w.test_start, w.test_end, "out_of_sample", result.trades));
                int sym_trade_count = 0;
                for (const auto& t : result.trades) sym_trade_count += (t.fill.symbol == sym) ? 1 : 0;
                manifest_slots[idx].push_back({sym, "walk_forward", wid, "out_of_sample", w.test_start, w.test_end,
                                               "completed", sym_trade_count});
            }
            core::platform::log_line("  \xE2\x9C\x93 window " + std::to_string(wid + 1) + ": done -- " +
                     std::to_string(result.trades.size()) + " OOS trades\n");
        });

        std::vector<WindowSummaryRow> summary;
        core::data::Table all_oos_windows;
        for (int wid = 0; wid < max_wf; ++wid) {
            for (auto& r : summary_slots[wid]) summary.push_back(std::move(r));
            for (auto& r : manifest_slots[wid]) manifest.push_back(std::move(r));
            append_window(all_oos_windows, std::move(tagged_slots[wid]));
        }

        write_summary_by_window(summary, walk_forward_phase_dir(label));
        drop_cross_window_duplicates_if_shifted(all_oos_windows, "walk-forward out-of-sample");
        core::reporting::write_combined_trades_csv(all_oos_windows, csv_dir(wf_combined_oos_dir(label)));
    } else {
        std::cout << label << ": no walk-forward windows.\n";
    }

    write_run_manifest(label, manifest);
    core::reporting::generate_rolling_reports(root, label);

    std::cout << "\nRolling validation complete for " << label << ".\n";
    std::cout << "  Root:         " << root.string() << "\n";
    std::cout << "  Backtest:     " << (root / "01_backtest").string() << "\n";
    std::cout << "  Walk-forward: " << (root / "02_walk_forward").string() << "\n";
    std::cout << "  Manifest:     " << (root / "run_manifest.csv").string() << "\n";
    return root;
}

}  // namespace core::rolling
