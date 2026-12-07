"""Generate the demo signal files for the four bundled sample strategies.

These strategies have NO trading edge -- they exist so anyone can run the engine end to end. Each
signal row is a daily stop-order bracket around the 09:00 price:

    BUY : entry stop = ref * (1 + ENTRY_PCT), stop loss = entry - dist, take profit = entry + 2 * dist
    SELL: mirrored below the reference price,  dist = STOP_PCT * ref

Output: <data>/signals/<strategy>/<SYMBOL>/<SYMBOL>.csv
Columns: date, signal, entry_time, exit_time, entry_order_price, stop_loss_price, take_profit_price

Usage (from the engine folder):  python scripts/generate_sample_signals.py [--data ../data]
Needs: pip install duckdb
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import duckdb

ENTRY_TIME, EXIT_TIME = "09:00:00", "20:00:00"
ENTRY_PCT, STOP_PCT, TP_R = 0.001, 0.003, 2.0


def direction_rule(name: str):
    """(index, prev_ref, ref) -> 'BUY' | 'SELL'."""
    rules = {
        "sample_momentum": lambda i, prev, ref: "BUY" if ref >= prev else "SELL",
        "sample_mean_reversion": lambda i, prev, ref: "SELL" if ref >= prev else "BUY",
        "sample_alternating": lambda i, prev, ref: "BUY" if i % 2 == 0 else "SELL",
        "sample_always_long": lambda i, prev, ref: "BUY",
    }
    return rules[name]


def daily_reference_prices(tick_files: list[Path]) -> list[tuple[str, float]]:
    """(date, first mid price at/after 09:00) for every weekday present in the tick files."""
    files = ", ".join(f"'{p.as_posix()}'" for p in tick_files)
    rows = duckdb.sql(f"""
        SELECT CAST(DateTime AS DATE) AS d, arg_min((Bid + Ask) / 2, DateTime) AS ref
        FROM read_parquet([{files}])
        WHERE CAST(DateTime AS TIME) >= TIME '{ENTRY_TIME}' AND dayofweek(DateTime) BETWEEN 1 AND 5
        GROUP BY d ORDER BY d
    """).fetchall()
    return [(str(d), float(ref)) for d, ref in rows]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[2] / "data"))
    args = ap.parse_args()
    data = Path(args.data)
    strategies = ["sample_momentum", "sample_mean_reversion", "sample_alternating", "sample_always_long"]

    for sym_dir in sorted(p for p in (data / "ticks").iterdir() if p.is_dir()):
        sym = sym_dir.name
        files = sorted(sym_dir.glob("*/*.parquet"))
        if not files:
            continue
        refs = daily_reference_prices(files)
        for strat in strategies:
            rule = direction_rule(strat)
            out = data / "signals" / strat / sym / f"{sym}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["date", "signal", "entry_time", "exit_time", "entry_order_price",
                            "stop_loss_price", "take_profit_price"])
                for i in range(1, len(refs)):
                    day, ref = refs[i]
                    side = rule(i, refs[i - 1][1], ref)
                    dist = STOP_PCT * ref
                    sign = 1 if side == "BUY" else -1
                    entry = ref * (1 + sign * ENTRY_PCT)
                    w.writerow([day, side, ENTRY_TIME, EXIT_TIME, round(entry, 5),
                                round(entry - sign * dist, 5), round(entry + sign * TP_R * dist, 5)])
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
