# Guide for AI assistants

This repo is built so an AI coding assistant can load it, run it and reason about its results without a human
explaining the layout first. Read this file, then `docs/DATA_ENGINEERING.md` and the engine's `config.json`.

## What is where
* `BCK_EG1_V.3.02/` — the engine (C++20, CMake). Never put data or results in here.
* `data/` — inputs: `ticks/` (weekly Parquet by ISO week), `specs/`, `signals/`, `holidays/`, `news/`.
* `results/<broker>/<strategy>_<account>_<runid>/` — one folder per distinct run (content-addressed).
* `comparisons/` — cross-strategy reports.

## How to run things (Windows / PowerShell, from `BCK_EG1_V.3.02/`)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/fetch_dependencies.ps1   # once
cmake -S . -B build -A x64
cmake --build build --config Release --parallel
.\build\Release\regression_tests.exe                                      # must pass before/after changes
.\build\Release\01_full_pipeline_cli.exe <strategy_name> --no-charts       # full pipeline for one strategy
python scripts/generate_sample_signals.py                                  # regenerate demo signals
```

## Rules of the road
1. **Everything is configured by JSON.** Change behaviour via `config.json` (engine-wide) or
   `strategies/<name>/config.json` (per strategy) — not by editing C++.
2. **Strategies are folders**, not code: `strategies/<name>/config.json` + signals in `data/signals/<name>/<SYMBOL>/`.
   Signal columns: `date, signal, entry_time, exit_time, entry_order_price, stop_loss_price, take_profit_price`.
3. **Every run is versioned.** The folder name ends in a fingerprint of config + signal bytes + broker specs.
   Same inputs → same folder (replaced); any change → new folder. Compare runs by reading
   `results/<broker>/run_index.csv`, `latest_run.json`, and each run's `RUN_SETTINGS.txt` / `run_manifest.json`.
4. **Outputs are plain files** (CSV, JSON, TXT, PNG) — read them directly; no API needed.
5. **Deterministic.** Randomness is seeded from config, so a result you cannot reproduce is a bug to report.
6. Tick data is **not** part of the run fingerprint; do not overwrite files in `data/ticks/` and then trust old run ids.
7. A corrupt tick file is treated as an empty week (silently). If trades are missing, check the tick files first.
8. Never commit `results/`, `comparisons/`, `build/`, or `BCK_EG1_V.3.02/third_party/` (see `.gitignore`).

## Typical tasks
* *"Does strategy X beat random?"* → run `01_full_pipeline_cli X`; read the coin-flip comparison in the run folder.
* *"What changed between two runs?"* → diff the two folders' `RUN_SETTINGS.txt`.
* *"Add a symbol"* → add ticks + `specs/<broker>/<SYMBOL>/specs.csv` + signals, then add it to `multi_asset.symbols`.
* *"Add a strategy"* → copy `strategies/sample_momentum/`, edit its `config.json`, provide signals.
