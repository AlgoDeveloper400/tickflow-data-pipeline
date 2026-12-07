# TickFlow: a tick-data backtest engine built as a data-engineering project

A C++20 tick-level backtesting engine, written up as a data-engineering project: weekly-partitioned Parquet in,
embedded DuckDB for ingestion, a deterministic simulator, and content-addressed (versioned) run outputs.
No trading knowledge is needed to follow it. The interesting parts are the data layout, the loader and the run
versioning.

## Problem statement

> You are hired as a data engineer at a quant firm. Their backtest engine replays years of tick data for
> dozens of symbols, and every experiment takes long enough that researchers run fewer of them.
> **How do you make data loading faster, and the whole run faster, without changing the results?**

**Where this comes from.** The first version of this engine was written in Python:
[Backtest-Engine-Pipeline](https://github.com/AlgoDeveloper400/Backtest-Engine-Pipeline). It consumes curated
lakehouse output (ticks, specs, news, signals) and replays it tick by tick. It was the *base engine*: correct, but
it became too slow once experiments multiplied. This C++ version is the upgrade. It keeps the same kind of inputs and
outputs and adds a cached, parallel loader and versioned runs.

This repo is a small working answer. It shows where the time goes, which levers were pulled, and how each run stays
reproducible and comparable. Details are in [docs/DATA_ENGINEERING.md](docs/DATA_ENGINEERING.md).

## Data flow

![Data flow](docs/img/data_flow.png)

| Stage | What happens |
|---|---|
| Inputs | Tick Parquet (partitioned by ISO week), broker specs CSV, signal CSV per strategy |
| DuckDB loader | Reads only the weeks a run needs, in parallel, into a compact in-memory tick array |
| Simulator | Replays ticks against signals, deterministic and seeded from config |
| Pipeline / run folder | Every run is written to its own versioned folder of plain CSV/JSON/TXT/PNG |

## What was measured

Loader-level checks on the sample data (DuckDB, one laptop; re-run with `python BCK_EG1_V.3.02/scripts/benchmark_loading.py`):

| Check | Result |
|---|---|
| Skipping the sort when a week is already ordered | the read is 1.85 to 2.08 times cheaper than sorting |
| Parallel reads, 32 weekly files | 1.84x faster with 8 workers than sequential |
| ZSTD rewrite of a weekly file | 22 to 35 % smaller |

Not measured yet: the C++ loader end to end, the Python base engine, or multi-year runs. No speed-up over the Python engine is claimed.

## Run versioning

![Run versioning](docs/img/run_versioning.png)

Each run folder ends in an 8-hex fingerprint of config + signals + broker specs. Same inputs overwrite the same
folder; any change creates a new one. See [docs/DATA_ENGINEERING.md](docs/DATA_ENGINEERING.md#8-how-backtest-runs-are-versioned).

## Quick start (Windows)

You need Visual Studio Build Tools ("Desktop development with C++"), CMake 3.20+ and Python 3.10+.
Sample data is included, so nothing else needs downloading except the two build dependencies.

```powershell
pip install pandas numpy matplotlib duckdb
cd BCK_EG1_V.3.02
powershell -ExecutionPolicy Bypass -File scripts/fetch_dependencies.ps1   # DuckDB + nlohmann/json, once
cmake -S . -B build -A x64
cmake --build build --config Release --parallel                          # first build is slow (large DuckDB header)
.\build\Release\regression_tests.exe                                      # 12 suites, should all pass
.\build\Release\01_full_pipeline_cli.exe sample_momentum --no-charts      # end-to-end run
```

Results appear in `results/Dukascopy/sample_momentum_<account>_<id>/`.

**About the FTMO step.** The pipeline output includes an FTMO (prop-firm challenge) stage. You can ignore it. It is
not part of this data-engineering project: it is a redacted module from another codebase that is not shared here.
If CMake complains about a different generator or path, delete `BCK_EG1_V.3.02/build/` and configure again.

## Repository layout

```
BCK_EG1_V.3.02/   the engine: C++ code, config.json, strategies/<name>/config.json
data/             inputs, sample set included (see data/README.md)
results/          outputs, created by the engine, git-ignored
comparisons/      cross-strategy reports, git-ignored
docs/             documentation and diagrams
AGENTS.md         guide for AI assistants
```

## Sample data

| Folder | Contents |
|---|---|
| `data/ticks/` | ISO weeks 1-4 of 2024 for 8 symbols (Parquet) |
| `data/specs/Dukascopy/` | contract specifications for 11 symbols |
| `data/signals/` | signals for 4 demo strategies (`python scripts/generate_sample_signals.py`) |
| `data/holidays/`, `data/news/` | calendars |

The four demo strategies have **no trading edge**; they exist only so anyone can verify the engine end to end.
The tick files are a small sample for testing only; see the disclaimers below.

## How this was built

Most of the code was developed with help from Claude, an AI assistant. My role was to write the steps it needed to
follow so that each piece was built correctly, and to review the work. I ran the tests and read the reports myself to
check that the results met the standards I set, rather than trusting the generated code on its own.

## Disclaimers and licence

- **Not financial advice.** This project is for education and engineering demonstration only. Nothing in it is
  investment, financial, legal or tax advice. Backtest results are hypothetical, are not a guide to future results,
  and trading involves a risk of loss.
- **Sample data only.** The data in `data/` is a small sample (4 ISO weeks per symbol), included only so the engine
  can be tested. The tick data is from Dukascopy and remains theirs, subject to Dukascopy's own terms. It is not
  complete, not guaranteed accurate, and not suitable for real trading decisions.
- **Personal use only.** The code and documentation are licensed for personal, non-commercial use. See
  [LICENSE](LICENSE).
- **No reverse engineering.** You may use the engine alongside an AI assistant, but you may not reverse engineer it
  with any tool, and you may not use an AI to reverse engineer, clone or rewrite it and present it as your own.

## AI-friendly by design

Behaviour is JSON-configured, outputs are plain files, runs are deterministic and self-describing, so an AI
assistant can build it, run it and read the results without a custom API. Start with [AGENTS.md](AGENTS.md).
