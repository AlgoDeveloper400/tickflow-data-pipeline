"""
Reproducible check of the data-loading claims in docs/DATA_ENGINEERING.md.

Run from the engine folder:   python scripts/benchmark_loading.py [--data ../data/ticks] [--repeats 5]
Needs: pip install duckdb

What it measures (with DuckDB's Python API, the same engine and the same query shape the C++ loader uses;
it does NOT time the C++ executable itself):
  1. Sort cost: reading a week as stored vs reading it with ORDER BY DateTime.
  2. Projection: reading the 3 columns the engine uses vs all 4.
  3. Parallel prefetch: reading every weekly file one after another vs in a thread pool (one connection per thread).
  4. Compression: size of each file as shipped vs rewritten with ZSTD.
  5. Daily window: share of ticks between 09:00 and 20:00. This is NOT a market session; it is the entry/exit
     time of the bundled demo strategies (see generate_sample_signals.py). Timezone of the data is not checked.
Each timing is the median of --repeats runs after one warm-up, so the numbers depend on your machine. The script
prints a Markdown table; compare ratios, not absolute seconds.
"""
import argparse, glob, os, statistics, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import duckdb

SEL3 = "SELECT CAST(epoch_ms(DateTime) AS BIGINT), CAST(Bid AS DOUBLE), CAST(Ask AS DOUBLE) FROM '{f}'"
SEL4 = "SELECT DateTime, Bid, Ask, Spread FROM '{f}'"


def timed(fn, repeats):
    fn()  # warm-up (file cache, JIT of the query plan)
    runs = []
    for _ in range(repeats):
        t = time.perf_counter(); fn(); runs.append(time.perf_counter() - t)
    return statistics.median(runs)


def fetch(con, sql):
    # Pull the full result as column arrays (what a loader needs); return the row count.
    cols = con.execute(sql).fetchnumpy()
    return len(next(iter(cols.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "..", "..", "data", "ticks"))
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.data, "*", "*", "week_*.parquet")))
    if not files:
        raise SystemExit(f"no tick files under {a.data}")
    files = [f.replace("\\", "/") for f in files]
    con = duckdb.connect()
    probe = {}
    for f in files:
        if "/BTCUSD/" in f and f.endswith("W02.parquet"): probe["BTCUSD"] = f
        if "/EURUSD/" in f and f.endswith("W02.parquet"): probe["EURUSD"] = f
        if "/US30/" in f and f.endswith("W02.parquet"): probe["US30"] = f

    print("## 1-2. Per-file read (median seconds, ISO week 2)\n")
    print("| symbol | rows | MB | as stored | with ORDER BY | sort cost | 3 columns | 4 columns | projection gain |")
    print("|---|---|---|---|---|---|---|---|---|")
    for sym, f in probe.items():
        rows = con.execute(f"SELECT count(*) FROM '{f}'").fetchone()[0]
        strictly = con.execute(
            f"SELECT bool_and(d > p) FROM (SELECT DateTime d, lag(DateTime) OVER () p FROM '{f}') WHERE p IS NOT NULL").fetchone()[0]
        t_plain = timed(lambda: fetch(con, SEL3.format(f=f)), a.repeats)
        t_sort = timed(lambda: fetch(con, SEL3.format(f=f) + " ORDER BY DateTime"), a.repeats)
        t_four = timed(lambda: fetch(con, SEL4.format(f=f)), a.repeats)
        print(f"| {sym} | {rows:,} | {os.path.getsize(f)/1e6:.1f} | {t_plain:.3f} | {t_sort:.3f} | {t_sort/t_plain:.2f}x | "
              f"{t_plain:.3f} | {t_four:.3f} | {t_four/t_plain:.2f}x |   (strictly increasing as stored: {strictly})")

    print(f"\n## 3. Reading all {len(files)} weekly files: one at a time vs thread pool\n")
    def seq():
        c = duckdb.connect()
        for f in files: fetch(c, SEL3.format(f=f))
    def par(workers):
        def one(f):
            c = duckdb.connect(); fetch(c, SEL3.format(f=f)); c.close()
        with ThreadPoolExecutor(workers) as ex: list(ex.map(one, files))
    t_seq = timed(seq, max(2, a.repeats // 2))
    print("| workers | seconds | speed-up vs sequential |\n|---|---|---|")
    print(f"| 1 (sequential) | {t_seq:.2f} | 1.00x |")
    for w in (2, 4, 8):
        t = timed(lambda: par(w), max(2, a.repeats // 2))
        print(f"| {w} | {t:.2f} | {t_seq/t:.2f}x |")

    print("\n## 4. Compression: as shipped vs rewritten with ZSTD\n")
    print("| symbol | shipped MB | ZSTD MB | change |\n|---|---|---|---|")
    with tempfile.TemporaryDirectory() as td:
        for sym, f in probe.items():
            out = os.path.join(td, sym + ".parquet").replace("\\", "/")
            con.execute(f"COPY (SELECT * FROM '{f}') TO '{out}' (FORMAT parquet, COMPRESSION zstd)")
            s0, s1 = os.path.getsize(f) / 1e6, os.path.getsize(out) / 1e6
            print(f"| {sym} | {s0:.1f} | {s1:.1f} | {100*(s1-s0)/s0:+.0f} % |")

    print("\n## 5. Share of ticks inside 09:00-20:00 (ISO week 2)\n")
    print("| symbol | share |\n|---|---|")
    for sym, f in probe.items():
        v = con.execute(f"SELECT avg(CASE WHEN hour(DateTime) BETWEEN 9 AND 19 THEN 1.0 ELSE 0 END) FROM '{f}'").fetchone()[0]
        print(f"| {sym} | {100*v:.0f} % |")


if __name__ == "__main__":
    main()
