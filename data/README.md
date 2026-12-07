# data/: engine inputs (outside the engine folder)

The engine never stores data inside its own folder. Everything it reads lives here, and every path is set in
`BCK_EG1_V.3.02/config.json` (relative paths resolve against the engine folder; absolute paths also work).

| Folder | Config key | Layout | Shipped sample |
|---|---|---|---|
| `ticks/` | `paths.tick_root` | `<SYMBOL>/<ISO year>/week_<ISO year>_W<NN>.parquet` (columns `DateTime, Bid, Ask, Spread`) | ISO weeks 1–4 of 2024 for 8 symbols |
| `specs/` | `paths.specs_root` | `<broker>/<SYMBOL>/specs.csv` (lot min/max/step, contract size, margin, and so on) | `Dukascopy` profile, 11 symbols |
| `signals/` | `signal_root` in `strategies/<name>/config.json` | `<strategy>/<SYMBOL>/<SYMBOL>.csv` (or `.parquet`) | 4 sample strategies, generated |
| `holidays/` | `holidays.holiday_root` | `<CCY>/<CCY>.parquet` | USD, EUR, GBP, JPY, ZAR |
| `news/` | `news.news_root` | `<CCY>/<CCY>.parquet` | USD, EUR, GBP, JPY, ZAR (the news filter is off by default) |

**Tick files are partitioned by ISO week**, so the folder is the ISO year, not the calendar year (ISO week 1 can
contain late-December dates).

**Signal file columns:** `date, signal (BUY/SELL/FLAT), entry_time, exit_time, entry_order_price,
stop_loss_price, take_profit_price`. Extra columns are ignored.

## Using your own data

1. Drop weekly tick Parquet files into `ticks/<SYMBOL>/<year>/` using the naming above.
2. Add `specs/<broker>/<SYMBOL>/specs.csv` (copy a shipped one and edit it).
3. Add the symbol to `multi_asset.symbols` in `config.json`.
4. Generate or write signals into `signals/<strategy>/<SYMBOL>/`.

> The sample tick files are a small slice of market data kept only so the engine can be exercised end to end.
> **Disclaimer.** The files here are a small sample (4 ISO weeks per symbol), included only to test the engine.
> The tick data is from Dukascopy and remains theirs, subject to Dukascopy's own terms. The samples are not
> complete or guaranteed accurate, are not financial advice, and are for testing this project (see the repository
> `LICENSE`). For more data, download it yourself from Dukascopy.
