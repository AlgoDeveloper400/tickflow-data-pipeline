# TickFlow: Data Engineering Documentation
TickFlow is a C++20 tick-level backtesting engine built as a **data-engineering pipeline**. It uses partitioned Parquet inputs, an embedded DuckDB ingestion layer, a deterministic simulator and content-addressed (versioned) outputs. It is also **AI-friendly**: an AI assistant can load the repo, run it and read the results directly (section 0). Trading logic is kept to a minimum here; the focus is data layout, ingestion, reproducibility and run time.


## Contents
| # | Section |
| ----- | ----- |
| P | Problem statement |
| 0 | AI-friendly by design |
| 1 | Repository layout |
| 2 | Quick start |
| 3 | How data is loaded |
| 4 | Why we partition by symbol and ISO week |
| 5 | Pulling data from a lakehouse (design only) |
| 6 | Other inputs: specs, signals, calendars, config |
| 7 | Architecture |
| 8 | How backtest runs are versioned |
| 9 | Pipeline steps |
| 10 | Strategies |
| 11 | Using your own data |
| 12 | Key configuration |
| 13 | Testing |
| 14 | Known limitations |
| 15 | Performance: where data engineering cuts run time |
---

## Disclaimers

- **Not financial advice.** This project is for education and engineering demonstration only. Backtest results are hypothetical and are not a guide to future results.
- **Sample data only.** The data in `data/` is a small sample (4 ISO weeks per symbol) included only so the engine can be tested. The tick data is from Dukascopy and remains theirs, subject to Dukascopy's own terms. It is not complete or guaranteed accurate.
- **Personal use only.** See the repository `LICENSE`.
- **No reverse engineering.** The engine may be used alongside an AI assistant, but it may not be reverse engineered with any tool, and an AI may not be used to reverse engineer, clone or rewrite it as someone else's own work.

## How this was built

Most of the code was developed with help from Claude, an AI assistant. The author wrote the step-by-step instructions
it had to follow so that each piece was built correctly. The author also ran the tests and read the reports to check
that proper standards were followed, so the results were verified by a person and not taken on trust.

## Problem statement
### Where this comes from: the base engine
The first version of this engine was written in Python: [Backtest-Engine-Pipeline](https://github.com/AlgoDeveloper400/Backtest-Engine-Pipeline). It is a downstream consumer of a data lakehouse. It takes the curated output (ticks, specs, news and signals) from local folders and replays it tick by tick through an execution model, with train/test splits, rolling-window validation and Monte Carlo analysis, in single-symbol and shared-account modes.

That Python engine is the **base engine**. It is correct, but it became the bottleneck as experiments multiplied. This C++ engine is the upgrade: it keeps the same kind of inputs and outputs and adds a cached, parallel loader and versioned runs.

```
Lakehouse (curated tables)  →  export to local folders  →  Base engine (Python)  →  This engine (C++ upgrade)
```
### The scenario
You have just been hired as a **data engineer at a quantitative trading firm**. The research team tests trading ideas by backtesting them on historical **tick data**: every bid/ask update, which means hundreds of thousands to over a million rows per symbol per week. One idea is never one run. It needs a parameter sweep, rolling-window validation, a Monte Carlo analysis, a "does it beat random?" baseline and several what-if comparisons, which easily adds up to **hundreds or thousands of runs per idea**, across many symbols and years.

The base engine is correct but slow. Researchers wait on every experiment, compute sits idle while data is parsed, and nobody can say with certainty which data produced which result.

**Your task: make data loading faster and the whole run much faster, without changing the answers.**

### Current pain points
| # | Problem | Evidence in this engine |
| ----- | ----- | ----- |
| 1 | **The same immutable data is read and parsed again and again.** Every pipeline step and child process re-parses the same weekly files. | The pipeline clears the tick cache before the heavy iceberg and take-profit steps "for memory", and the iceberg step runs in a fresh process. |
| 2 | **Most parsed data is never used.** Strategies trade inside a daily window (the four demo strategies enter at 09:00 and exit at 20:00), but whole weeks, all hours, are loaded. | Only 46 to 70 % of sample ticks fall inside that demo window (see the note in section 15.1). |
| 3 | **Memory is used inefficiently**, which forces the cache clearing described in (1). | Whole-week granularity, no partial eviction, and a 24-byte tick struct. |
| 4 | **Data is stuck on one machine.** Scaling out sweeps and rolling windows means copying the whole archive to every worker. | The local filesystem is the only supported source. |
| 5 | **Data is neither versioned nor validated.** Tick data is not part of the run fingerprint, and a corrupt file silently becomes an empty week. | Run identity covers config, signals and specs only. |
| 6 | **Results are piles of CSV files.** Comparing many runs means opening many files. | There is one folder per run and no cross-run table. |
### Goals and success criteria
| # | Goal | How we will know |
| ----- | ----- | ----- |
| G1 | **Faster data loading:** less time between "run started" and "ticks ready". | Load-phase time per run, measured before and after (section 15.6). |
| G2 | **Faster end-to-end runs:** repeat runs and multi-step pipelines no longer pay the load cost again. | Wall-clock time of the full pipeline on a fixed sample. |
| G3 | **Identical results** (a hard constraint). | The same run fingerprint, trades and summary after every optimisation. |
| G4 | **Reproducible data lineage:** every run records which data it used. | A data version is recorded in `run_manifest.json`. |
| G5 | **Loud failures:** bad or missing data stops the run or raises a warning, and never silently shrinks the sample. | A corrupt-file test fails the run. |
| G6 | **Ready to scale out:** many workers can read the same data. | Design in section 5; the jobs are already independent. |
Target numbers (for example, "repeat runs load at least 3 times faster") are deliberately **not claimed here**. They are set _after_ a baseline is measured, and only measured gains are reported. No Python-versus-C++ speed comparison has been measured yet.

### Out of scope
- Speeding up the simulation logic itself (fills, margin, Monte Carlo). Data engineering keeps it fed but does not rewrite it.
- Changing any strategy or signal.
- Real-time or live trading data.
### Constraints
- Windows and MSVC, with embedded DuckDB (no database server).
- The weekly ISO-partitioned Parquet layout is a contract with whoever produces the data, so it stays.
- The engine must be deterministic: the same inputs and settings must give identical trades.
### The plan (and where it lives in this document)
1. **Understand the current path:** how data is loaded and why it is partitioned this way (sections 3 and 4).
2. **Measure first:** add load, simulate and write timers and take a baseline (sections 15.1 and 15.6).
3. **Remove repeated work:** shared cache, evict-as-you-go, persistent decoded cache (section 15.2, levers 1 to 6).
4. **Read less data:** a session-filtered derived table, compression and row-group statistics (section 15.2, levers 7 to 9).
5. **Make runs reproducible and safe:** pin data versions and fail loudly on bad files (sections 5.3 and 14).
6. **Scale out:** use the lakehouse as a shared immutable store, with local caches on workers (sections 5 and 15.3).
7. **Make results queryable:** also write results as partitioned Parquet (section 15.5).
8. **Prove it:** apply one lever at a time, and the results must stay identical (section 15.6).
---

## 0. AI-friendly by design
The engine is meant to be operated by an AI coding assistant (for example Claude Code, or any agent with shell and file access) as comfortably as by a person. Nothing special is installed. The repo is simply built so that an agent can understand it, change it safely and check its own work.

| Property | Why it helps an AI |
| ----- | ----- |
| **Everything is configured by JSON** (`config.json`, `strategies/<name>/config.json`) | An agent changes behaviour by editing a small, structured file, with no C++ edits. |
| **Strategies are folders, not code** | Adding a strategy means copying a folder, editing its config and providing a signal file. |
| **Command-line entry points** (`scripts/01…15`, one `.exe` per task, `--no-charts`) | Every task is one shell command with a clear exit status. |
| **Outputs are plain files** (CSV, JSON, TXT, PNG) | An agent reads results straight from disk, with no API or database. |
| **Versioned, self-describing runs** | Each run folder has `RUN_SETTINGS.txt` and `run_manifest.json`, and `run_index.csv` lists every run. |
| **Deterministic** (seeded randomness) | An agent can verify a change by re-running and diffing. |
| **Regression test suite** (`regression_tests.exe`, `pytest tests_python`) | An agent can prove it did not break the engine. |
| **Inputs and outputs live outside the engine folder** | An agent knows exactly where it may read and write. |
| **`AGENTS.md` at the repo root** | A short operating guide for assistants: layout, commands, rules and typical tasks. |
**A typical AI-assisted loop:** read `AGENTS.md` and this document, build and run `regression_tests.exe`, edit a strategy config or its signals, run `01_full_pipeline_cli <strategy>`, then read `results/<broker>/run_index.csv` and the new run's files, compare with the previous run, report, and repeat.

**Honest scope:** "AI-friendly" means _easy for an agent to drive through files and the command line_. The repo does **not** ship a dedicated agent API or MCP server.

---

## 1. Repository layout

![Repository layout](img/repo_layout.png)

```
<repo>/
├── AGENTS.md              guide for AI assistants
├── BCK_EG1_V.3.02/        the engine (code + config)
│   ├── core/              engine modules (C++) and analysis/reporting (Python)
│   ├── scripts/           numbered CLI entry points, generate_sample_signals.py, fetch_dependencies.ps1
│   ├── strategies/        file_signals/ (generic loader) + 4 sample strategies (config only)
│   ├── tests/             C++ regression tests
│   ├── tests_python/      Python tests
│   ├── third_party/       DuckDB + nlohmann/json (fetched, not committed)
│   ├── config.json        engine-wide settings
│   └── CMakeLists.txt
├── data/                  INPUTS  (ticks, specs, signals, holidays, news)
├── results/               OUTPUTS (one folder per versioned run)
├── comparisons/           OUTPUTS (cross-strategy reports)
└── docs/                  documentation and diagrams
```
Rule: **the engine folder never holds data or results.** Everything it reads or writes is a path in `config.json`.

---

## 2. Quick start (Windows)
Requirements: Visual Studio Build Tools (C++ workload), CMake 3.20 or later, and Python 3.10 or later with `pandas numpy matplotlib duckdb`. Sample data is included.

```powershell
cd BCK_EG1_V.3.02
powershell -ExecutionPolicy Bypass -File scripts/fetch_dependencies.ps1
cmake -S . -B build -A x64
cmake --build build --config Release --parallel
.\build\Release\regression_tests.exe
.\build\Release\01_full_pipeline_cli.exe sample_momentum --no-charts
```
---

## 3. How data is loaded

![Data flow](img/data_flow.png)

This describes the behaviour of `core/data/data_loader.cpp` today. See the tick-loading diagram below.

![Tick loading](img/tick_loading.png)

### 3.1 The on-disk contract
```
data/ticks/<SYMBOL>/<ISO year>/week_<ISO year>_W<NN>.parquet
```
Columns: `DateTime` (a timezone-naive timestamp with millisecond precision), `Bid`, `Ask` and `Spread` (the engine ignores `Spread`). Example: `data/ticks/BTCUSD/2024/week_2024_W03.parquet`.

### 3.2 The request path
1. **The simulator asks for one day:** `get_day_ticks(symbol, day)`. The file layout is hidden behind this call.
2. **Day to partition.** The day is converted to its ISO calendar (year, week), and the path is built from `paths.tick_root`.
3. **Cache lookup.** The key is `(symbol, ISO year, ISO week)`. A hit returns the already-parsed week, and a miss loads the whole week.
4. **Read with DuckDB.** One embedded DuckDB database is shared by the process, and every thread opens its own connection. The query is a plain projection of the three needed columns.
5. **Columnar consumption.** Rows are pulled chunk by chunk (not row by row) and **bucketed by calendar day**.
6. **Ordering guarantee.** The loader first reads in file order and checks that timestamps are _strictly increasing_. If they are, no sort is needed (measured at about 1.9 to 2.1 times faster than always sorting, see section 15.1). Otherwise it re-reads with `ORDER BY DateTime`.
7. **Cache and return.** The week is stored, and the requested day's ticks are returned.
A tick is just `{ts_ms, bid, ask}`. Timestamps are wall-clock and timezone-naive.

### 3.3 Prefetching and concurrency
- The loader works out which `(symbol, week)` pairs a run needs that are **not** yet cached, and reads them in a thread pool of up to 8 workers.
- In portfolio mode, the missing weeks of all symbols go into **one** work queue, so workers stay busy across symbol boundaries.
- The cache is guarded by a mutex, and the file read happens outside the lock.
### 3.4 Memory model
- A whole **week of ticks per symbol** is the unit of memory. In the sample, a week is roughly 3.5 to 13 MB compressed on disk and several times that in RAM.
- Cache entries are never evicted individually; the cache is only cleared as a whole. The pipeline clears it between heavy steps.
### 3.5 What happens when data is missing or broken
| Situation | Behaviour |
| ----- | ----- |
| No file for that week | Empty result, so the day is skipped and the run continues. |
| Day outside the requested window | Empty result, and the file is not read. |
| Week file exists but the day has no ticks | Empty day, skipped. |
| **Corrupt or unreadable Parquet file** | **Silently treated as an empty week** (see section 14). |
| Duplicate or out-of-order timestamps | Handled by the ordered re-read. |
---

## 4. Why we partition by symbol and ISO week
The question for any partition scheme is: _what is the smallest unit one backtest step needs, and how many reads does a run make?_ The simulator walks **forward through time, one symbol at a time, one day at a time**, and needs every tick of each day.

| Granularity | What goes wrong |
| ----- | ----- |
| Per tick or per row group | Millions of requests, and a day is always read in full anyway. |
| **Per day** | About 250 to 365 files per symbol-year. On object storage, the small-files problem dominates. |
| **Per ISO week (chosen)** | About 52 files per symbol-year: large enough to read efficiently and small enough to hold in memory. One read serves 5 to 7 simulated days. |
| Per month | 4 to 5 times the memory per load, and a window starting mid-month still pays for the whole month. |
| Per year | The whole year must be in RAM before the first day can be simulated. |
Other reasons:

- **Trading days rarely straddle it.** ISO weeks run Monday to Sunday, and most symbols in the sample (the forex pairs and indices) have ticks on Monday to Friday only, so the weekend gap falls on the boundary. The exception is BTCUSD, which also has Saturday and Sunday ticks, but those still sit inside one ISO week.
- **It is a pure function of the date.** ISO-8601 numbering needs no configuration.
- **Symbol comes first.** Runs are per symbol, and portfolio runs request several symbols' weeks in parallel.
- **One key does four jobs.** _(symbol, ISO year, ISO week)_ is the partition, the cache key, the file and the unit of parallelism.
- **Ingestion is cheap and incremental.** A new week is one new file. Old files are never rewritten, which keeps old runs reproducible.
**Gotcha:** the folder is the **ISO year, not the calendar year**. Always resolve a date through the ISO calendar.

**Trade-off:** weekly files mean reading up to 5 days of data to simulate 1. For this access pattern that is cheap, but random single-day lookups would favour daily partitions.

---

## 5. Pulling data from a lakehouse (design only)
>  **Status:** today the engine reads **local files only**. This section describes how the loader could be extended to read from a lakehouse (S3, ADLS or GCS with an Iceberg or Delta table, or partitioned Parquet in object storage). See the diagram below. The base Python engine already sits downstream of such a lakehouse, but it reads an export of it from local folders. 

![Lakehouse design (proposed)](img/lakehouse.png)

### 5.1 Why it is a small change
All tick access goes through one narrow seam in `core/data/data_loader.cpp`: `week_file_path(...)`, `read_week_parquet(path)` and the local `exists` checks. Everything above that seam (cache, prefetch pool, day bucketing and simulator) only deals with `(symbol, ISO year, ISO week)` and `Tick`. DuckDB can already read remote Parquet and open Iceberg and Delta tables through extensions.

### 5.2 Proposed design
1. **Introduce a `TickSource` interface** with `week_exists(...)` and `read_week(...)`. Today's code becomes `LocalParquetSource`, and a new `LakehouseSource` is chosen by a config key such as `paths.tick_source`.
2. **Table layout.** Use the partition columns `symbol`, `iso_year` and `iso_week`, either as Hive-style folders (`s3://bucket/ticks/symbol=BTCUSD/iso_year=2024/iso_week=03/*.parquet`) or as an Iceberg or Delta table.
3. **The query changes, but its shape does not.** The loader filters on the partition columns, so **partition pruning** opens exactly one week for one symbol.
4. **`week_exists`** becomes a metadata lookup instead of a filesystem check.
5. **Caching matters more.** Each week is a network read, so the in-memory cache and the prefetch pool become the main levers. An optional local scratch cache avoids repeat downloads.
6. **Credentials never go in `config.json`**, because it is hashed into run ids and committed to git. Use DuckDB secrets, environment variables or the cloud's default credential chain.
7. **Extensions.** `httpfs`, plus `iceberg` or `delta`, must be installed (pre-install them in locked-down environments).
```sql
SELECT CAST(epoch_ms(DateTime) AS BIGINT) AS ts_ms, CAST(Bid AS DOUBLE), CAST(Ask AS DOUBLE)
FROM read_parquet('s3://bucket/ticks/*/*/*/*.parquet', hive_partitioning = true)
WHERE symbol = 'BTCUSD' AND iso_year = 2024 AND iso_week = 3
```
### 5.3 Reproducibility: the part that must change
Today the run fingerprint does not include tick data. A lakehouse table is _mutable_ (corrections and backfills happen), so identical settings could give different results over time. For lakehouse runs, the manifest must pin the data version:

- Iceberg: record the **snapshot id** and read with time travel. Delta: record the **table version**.
- Include that version in the fingerprint and in `run_manifest.json`, so a new snapshot produces a **new run folder**.
- For plain Parquet in S3, record the `ETag` and `LastModified` of each partition read.
### 5.4 Decisions to make before building it
- Store timestamps as explicit UTC in the lake, and convert them consistently in the loader.
- Keep ISO week as the partition key, and make sure lake-side compaction preserves it.
- Set a failure policy: over a network, transient failures must be **retried and then raised**, not turned into missing data.
---

## 6. Other inputs
### 6.1 Contract specifications
`data/specs/<broker>/<SYMBOL>/specs.csv` holds lot min/max/step, contract size, tick size and value, margin and currencies. `paths.broker` selects the profile. The shipped sample uses the **Dukascopy** profile (`data/specs/Dukascopy/`, with `paths.broker` set to `Dukascopy`), so runs land in `results/Dukascopy/`. A symbol with no specs file for the selected broker is skipped with a warning. Specs are **part of the run fingerprint**.

### 6.2 Signals
`data/signals/<strategy>/<SYMBOL>/<SYMBOL>.csv` (or `.parquet`):

| Column | Meaning |
| ----- | ----- |
| `date`  | Trading day |
| `signal`  | BUY, SELL or FLAT |
| `entry_time`, `exit_time`  | HH:MM:SS |
| `entry_order_price`  | Stop-order trigger price |
| `stop_loss_price`, `take_profit_price`  | Protective levels |
**Signals are data, not code.** Whatever produced them can live elsewhere. Signal files are **part of the run fingerprint** (their content is hashed).

### 6.3 Calendars (optional)
`data/holidays/<CCY>/<CCY>.parquet` skips whole days, and `data/news/<CCY>/<CCY>.parquet` blocks entries around events. The news filter is **off** by default, and holidays are on.

### 6.4 Configuration is data too
`config.json` and `strategies/<name>/config.json`. Relative paths resolve against the engine folder. Both files feed the run fingerprint.

---

## 7. Architecture
| Layer | Where | Job |
| ----- | ----- | ----- |
| Configuration | `core/config`  | Load once, resolve paths, typed access |
| Ingestion | `core/data`  | DuckDB reads, ISO-week cache, specs cache |
| Strategy interface | `core/strategy`, `strategies/`  | Turn a signal file into `TradeSignal` objects |
| Simulation | `core/simulation`, `core/execution`  | Tick-level order simulation, in single-symbol and shared-account portfolio modes |
| Pipelines | `core/pipelines`, `core/rolling`, `core/sizing`  | Backtest, rolling validation, Monte Carlo, comparisons |
| Versioning | `core/config/run_identity`  | Content-addressed run folders |
| Reporting | `core/reporting`, `core/analysis`, `core/comparison` (Python) | Charts and statistics from CSV outputs |
Design properties: **deterministic**, **lazy partitioned reads** and **strategy isolation**. Backtests run in-process, while the iceberg step and the Python steps run as child processes that inherit `BCK_RUN_FOLDER`.

---

## 8. How backtest runs are versioned

![Run versioning](img/run_versioning.png)

Every distinct test gets its own results folder, named `<strategy>_<account size>_<id>`, for example `sample_momentum_200k_3fa91c2e`.

**The id is a content fingerprint** (8 hex characters, FNV-1a) of everything that decides the results:

1. the root `config.json` and the strategy's `config.json`, with `_comment*` keys removed and output-location and pipeline-toggled keys left out;
2. the **content hash** of every signal file (never modified dates);
3. the content hash of the selected broker's `specs.csv` files.
Consequences:

- The same settings and the same data give the same id and the same folder, and a re-run **replaces** it.
- Changing one setting, one signal byte or one spec value gives a new id, so a **new folder appears beside the old one**.
- Each folder has `RUN_SETTINGS.txt` and `run_manifest.json`.
- `results/<broker>/run_index.csv` lists every run, and `latest_run.json` maps each strategy to its latest folder.
- The engine exports `BCK_RUN_FOLDER`, so Python scripts and child processes write into the **same** run folder.
Not covered by the fingerprint: **tick data** (see section 5.3) and the engine's own code version.

---

## 9. Pipeline steps (`01_full_pipeline_cli <strategy>`)
1. Baseline multi-symbol backtest with an in-sample and out-of-sample split
2. Rolling-window validation
3. Monte Carlo (seeded)
4. Coin-flip baseline: a seeded random-direction comparison
5. Iceberg versus normal order comparison
6. Take-profit on/off comparison
7. Prop-firm (FTMO) challenge simulation (config-driven). This step can be ignored: it is outside the scope of this repository, being a redacted module from another codebase that is not shared here.

Other CLIs: `02` runs every strategy, `03` and `10` run backtests, `04` and `12` run rolling validation, `13` and `14` run sizing sweeps, and `09` compares strategies. `--no-charts` skips plotting.

---

## 10. Strategies
A strategy is a folder, `strategies/<name>/`, with a `config.json` and signals in `data/signals/<name>/`. The bundled samples have **no trading edge**; they only prove the engine works. They are `sample_momentum`, `sample_mean_reversion`, `sample_alternating` and `sample_always_long`, and `scripts/generate_sample_signals.py` generates their signals.

---

## 11. Using your own data
1. Put weekly tick Parquet files in `data/ticks/<SYMBOL>/<ISO year>/week_<ISO year>_W<NN>.parquet`.
2. Add `data/specs/<broker>/<SYMBOL>/specs.csv` (copy a shipped one).
3. Add the symbol to `multi_asset.symbols` in `config.json`.
4. Put signals in `data/signals/<strategy>/<SYMBOL>/`.
The shipped sample covers ISO weeks 1 to 4 of 2024 for 8 symbols, with Dukascopy specs for 11 symbols. That is enough to exercise everything, but not enough for meaningful statistics. Check your data vendor's licence before redistributing market data.

---

## 12. Key configuration (`config.json`)
| Section | Purpose |
| ----- | ----- |
| `paths`  | Tick, specs, output and comparison roots, plus `broker`  |
| `trading`  | Initial capital, drawdown stop, execution, commission, leverage |
| `iceberg`  | Partial-fill mechanics |
| `validation`  | Rolling-window ratios, window count, parallel cores |
| `walk_forward`  | In-sample and out-of-sample split |
| `multi_asset`  | Symbol list and per-day signal cap |
| `monte_carlo`, `coin_flip_baseline`  | Simulation counts and seeds |
| `news`, `holidays`  | Filters and calendar roots |
| `lot_scaling`  | Lot scaling as the account grows |
| `sizing_sweep`  | Sweep ranges |
| `ftmo`  | Prop-firm challenge simulation rules (independent of the broker specs profile) |
---

## 13. Testing
- C++: `regression_tests.exe` runs 12 suites covering config, run identity, execution, margin, rolling windows, signal loading (checked against an independent DuckDB oracle), portfolio simulation and news/holiday handling.
- Python: `pytest tests_python`.
- The signal-loading test runs against the **active** strategy.
---

## 14. Known limitations
- **A corrupt or unreadable tick file is treated as an empty week, silently.** For production data this should become a hard error with retries.
- Tick data is not part of the run fingerprint.
- The week cache cannot be partially evicted.
- Only the local filesystem is supported; the lakehouse path in section 5 is a design, not code.
- The build targets Windows and MSVC only.
- There is no dedicated agent API or MCP server.
---

## 15. Performance: where data engineering cuts run time
A run is **load, then simulate, then write**. Data engineering attacks the _load_ and _write_ steps and keeps _simulate_ fed. This section states which levers are already in the code, which are proposals, and what has been measured.

### 15.1 Where the time goes (what we know)
Measured on the shipped sample (ISO week 2 of 2024) with `BCK_EG1_V.3.02/scripts/benchmark_loading.py`. It uses DuckDB's Python API with the same query shape as the C++ loader, takes the median of 3 runs after a warm-up, and **does not time the C++ executable**. Numbers come from one Windows laptop, so compare the ratios and re-run the script on your own machine.

| Symbol | Rows per week | File size | Read as stored | Read with `ORDER BY` | Sort cost | Already strictly increasing? | Ticks inside the demo window 09:00 to 20:00 |
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| BTCUSD | 1,225,246 | 12.8 MB | 0.41 s | 0.82 s | 1.99x | yes | 46 % |
| EURUSD | 485,362 | 3.8 MB | 0.22 s | 0.47 s | 2.08x | yes | 70 % |
| US30 | 454,936 | 4.3 MB | 0.23 s | 0.43 s | 1.85x | yes | 63 % |

What the measurements show:

- **Sorting (lever 1).** All three sample files are already in order, so the fast path skips a sort that would cost 1.85 to 2.08 times the read time.
- **Parallel reads (lever 3).** Reading all 32 sample files with one connection per thread: 5.70 s sequentially, 4.86 s with 2 workers (1.17x), 3.42 s with 4 (1.67x) and 3.10 s with 8 (1.84x). Gains flatten past 4 workers on this machine.
- **Column projection (lever 2).** Reading 3 columns instead of 4 was 1.10 to 1.69 times faster. The size of the gain varies by file, so treat it as small.
- **ZSTD (lever 8).** Rewriting a week with ZSTD shrank files by 22 % (BTCUSD, 12.8 to 10.1 MB) and 35 % (EURUSD and US30). Decode speed after rewriting was not measured.
- **Daily window (lever 7).** 30 to 54 % of the ticks lie outside 09:00 to 20:00, so a window-filtered table would hold 46 to 70 % of the rows. **Why 09:00 to 20:00?** It is not a market session. It is the entry time (09:00) and exit time (20:00) written into the four demo strategies' signal files by `scripts/generate_sample_signals.py`, chosen arbitrarily for the demo. It is used here only to show how much of a week's data a strategy with a fixed daily window would never touch. The timezone of the tick timestamps was not checked, and a real strategy with a different window would give a different share, so measure your own window before relying on this number. The benchmark script counts hours 9 to 19 inclusive.

Not measured: the C++ loader itself, the Python base engine, any multi-year run, or the effect of the cache. The 4 sample weeks per symbol are too small to extrapolate to years of data.

- A week is **0.5 to 1.2 million rows**, and a multi-symbol, multi-year run reads thousands of such weeks. _This is an extrapolation, not a measurement:_ a single symbol over 8 years is about 400 weekly files, and no timing for that has been taken.
- The tick cache is **cleared before the heavy iceberg and take-profit steps "for memory"**, and the iceberg step runs in a fresh process, so those steps **re-read and re-parse the same weeks**.
- Strategies act only inside a daily window (09:00 to 20:00 for the demo strategies), yet whole weeks, all hours, are parsed.
### 15.2 Levers and their status
| # | Lever | Where it cuts time | Status |
| ----- | ----- | ----- | ----- |
| 1 | **Ordered Parquet and the "strictly increasing" fast path** | Removes a per-week sort | **In the code**; measured 1.85 to 2.08 times cheaper than sorting (section 15.1) |
| 2 | **Column projection** and **columnar chunk reads** | Less I/O and no per-cell boxing | **In the code**; measured 1.1 to 1.7 times faster than reading all columns |
| 3 | **Parallel prefetch** (up to 8 workers, one queue across symbols) | Overlaps file reads | **In the code**; measured 1.84x with 8 workers on 32 files |
| 4 | **One shared in-process cache** | Parallel windows and cells reuse one read per week | **In the code** |
| 5 | **Evict-as-you-go instead of clear-all** | Lower peak memory, no re-read between steps | _Proposed_ |
| 6 | **Persistent decoded cache** (one memory-mappable binary per week) | Removes re-parsing across steps, processes and runs | _Proposed_ |
| 7 | **Session-filtered derived table (a "silver" layer)** | 30 to 54 % fewer rows in the sample | _Proposed_; first verify that nothing uses out-of-window ticks |
| 8 | **ZSTD compression and row-group statistics** | Smaller files (22 to 35 % in the sample) and skipped row groups | _Proposed_; decode speed not measured |
| 9 | **Compact in-memory tick** (24 down to 16 bytes) | About 33 % less RAM | _Proposed_; precision must be checked |
| 10 | **Lakehouse as a shared, immutable store** (section 5) | Many jobs read the same data without copying it | _Design only_ |
### 15.3 What a lakehouse does and does not provide
**It should not be expected to** make a single run on one machine faster by itself. Reading from a local NVMe drive is normally quicker than reading over a network, and the loader already skips unused columns and unused weeks locally. _This is reasoning, not a measurement: no lakehouse or network read has been benchmarked here._

**It does** provide the following. These benefits describe lakehouse design in general and are not measured in this project, because the lakehouse source is design only (section 5).

- **Scale-out.** Rolling windows, sweep cells, Monte Carlo batches and per-strategy pipelines are independent jobs, and shared data lets many workers run them without full local copies.
- **Reproducibility.** Snapshot pinning answers the question "which data produced this run?".
- **Incremental ingestion and compaction.** New weeks are appended, and small files are compacted offline.
- **Governance and cost control.** Access control, retention and cheap storage tiers.
- **Metadata instead of scanning.** "Which weeks exist?" becomes a catalog lookup.
### 15.4 Keeping the compute side fed
Rolling-window jobs and sweep cells are CPU-bound thread-pool work, and the data layer must never starve them. That means one read per week regardless of thread count (lever 4), prefetching ahead of the simulation clock (lever 3), and enough memory headroom for the cache to survive between steps (levers 5 and 9).

### 15.5 Results are data too (the write side)
Each run writes CSV, JSON and PNG files into its own folder. That is good for inspecting one run but awkward across many. Also writing summaries and trades as Parquet, partitioned by `strategy` and `run_id`, lets a single DuckDB query answer cross-run questions. It is also the natural place for lineage columns (run id, data snapshot id and code version).

### 15.6 How to prove it (so only measured gains are claimed)
1. Add timers around **load**, **simulate** and **write**, and print them per step.
2. Run `python scripts/benchmark_loading.py` for the loader-level numbers above. Then record a baseline of the C++ run on the sample, then on a larger multi-year slice (and, if wanted, against the base Python engine).
3. Apply **one lever at a time** and re-measure, keeping a before-and-after table.
4. Check that results are identical (same fingerprint, same trades) after each change.
Until steps 2 and 3 are done, treat every "proposed" lever as a hypothesis, not a promised speed-up.

