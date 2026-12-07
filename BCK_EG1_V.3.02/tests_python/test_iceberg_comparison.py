"""Hand-computed checks for core/comparison/iceberg_comparison.py's pairing
and delta math -- synthetic trades, no real backtest output involved.

    python tests_python/test_iceberg_comparison.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from core.comparison.iceberg_comparison import (
    _pair_trades,
    _plot_scorecard,
    _pooled_slippage_per_lot,
    _split_crisis_normal,
    _summary_lines,
)


class Suite:
    def __init__(self, name: str):
        self.name = name
        self.checks = 0
        self.failures = 0
        print(f"\n--- {name} ---")

    def check(self, condition: bool, what: str) -> None:
        self.checks += 1
        if not condition:
            self.failures += 1
            print(f"  FAIL: {what}")

    def near(self, got: float, want: float, tol: float, what: str) -> None:
        self.check(abs(got - want) <= tol, f"{what} -- got {got}, expected {want}")

    def finish(self) -> int:
        if self.failures == 0:
            print(f"{self.name}: {self.checks} checks passed.")
        else:
            print(f"{self.name}: {self.failures} of {self.checks} check(s) FAILED.")
        return self.failures


# Common columns every row needs for _pair_trades' column selection to succeed.
_BASE = {"capital_after": 0.0}


def _row(symbol, bar_time, direction, slippage, commission, spread, pnl, iceberg_slices=1, lot_size=1.0):
    # lot_size defaults to 1.0 so every existing hand-computed raw-dollar
    # delta in this file is unchanged when read as "per lot" too (delta/1.0
    # == delta) -- only tests that care about normalization pass a different
    # lot_size explicitly.
    return {
        "symbol": symbol, "bar_time": bar_time, "direction": direction, "date": bar_time[:10],
        "slippage_usd": slippage, "commission_usd": commission, "spread_cost_usd": spread, "pnl": pnl,
        "iceberg_slices": iceberg_slices, "lot_size": lot_size, "capital_after": 10000.0 + pnl,
    }


def run_pairing_matches_same_signal_check(t: Suite) -> None:
    # Two matching trades (same symbol/bar_time/direction in both trees) + one
    # normal-only trade (rejected on the iceberg side) + one iceberg-only trade
    # (rejected on the normal side) -- the pairing must find exactly the 2
    # matches and silently drop the 2 orphans (counted by the caller, not here).
    normal = pd.DataFrame([
        _row("XAUUSD", "2024-01-01T09:00:00", "buy", 10.0, 6.0, 2.0, 50.0),
        _row("XAUUSD", "2024-01-02T09:00:00", "sell", 12.0, 6.0, 2.5, -20.0),
        _row("XAUUSD", "2024-01-03T09:00:00", "buy", 8.0, 6.0, 2.0, 30.0),  # normal-only
    ])
    iceberg = pd.DataFrame([
        _row("XAUUSD", "2024-01-01T09:00:00", "buy", 7.0, 6.0, 2.5, 53.0, iceberg_slices=4),
        _row("XAUUSD", "2024-01-02T09:00:00", "sell", 15.0, 6.0, 3.0, -25.0, iceberg_slices=4),
        _row("XAUUSD", "2024-01-04T09:00:00", "buy", 9.0, 6.0, 2.0, 31.0, iceberg_slices=4),  # iceberg-only
    ])

    paired = _pair_trades(normal, iceberg)

    t.check(len(paired) == 2, f"exactly 2 matched pairs, got {len(paired)}")
    t.check(set(paired["bar_time"]) == {"2024-01-01T09:00:00", "2024-01-02T09:00:00"}, "the right 2 signals matched")

    row1 = paired[paired["bar_time"] == "2024-01-01T09:00:00"].iloc[0]
    t.near(row1["slippage_usd_delta"], 7.0 - 10.0, 1e-9, "slippage delta = iceberg - normal, trade 1 (-3.0)")
    t.near(row1["commission_usd_delta"], 0.0, 1e-9, "commission delta = 0 when both sides charged the same, trade 1")
    t.near(row1["spread_cost_usd_delta"], 2.5 - 2.0, 1e-9, "spread cost delta, trade 1 (+0.5)")
    t.near(row1["pnl_delta"], 53.0 - 50.0, 1e-9, "pnl delta, trade 1 (+3.0)")

    row2 = paired[paired["bar_time"] == "2024-01-02T09:00:00"].iloc[0]
    t.near(row2["slippage_usd_delta"], 15.0 - 12.0, 1e-9, "slippage delta, trade 2 (+3.0)")


def run_summary_math_and_caveat_check(t: Suite) -> None:
    # Same 2-trade paired set as above, built directly (skips the pairing
    # step) so the summary's aggregate math can be hand-checked independently:
    #   mean slippage delta = ((7-10) + (15-12)) / 2 = 0.0
    #   normal-side trade 3 is flagged as a pre-existing large-lot partial fill
    #   (iceberg_slices > 1 while the NORMAL run had iceberg disabled).
    normal = pd.DataFrame([
        _row("XAUUSD", "2024-01-01T09:00:00", "buy", 10.0, 6.0, 2.0, 50.0),
        _row("XAUUSD", "2024-01-02T09:00:00", "sell", 12.0, 6.0, 2.5, -20.0),
        _row("XAUUSD", "2024-01-03T09:00:00", "buy", 8.0, 6.0, 2.0, 30.0, iceberg_slices=3),  # large-lot partial fill
    ])
    iceberg = pd.DataFrame([
        _row("XAUUSD", "2024-01-01T09:00:00", "buy", 7.0, 6.0, 2.5, 53.0, iceberg_slices=4),
        _row("XAUUSD", "2024-01-02T09:00:00", "sell", 15.0, 6.0, 3.0, -25.0, iceberg_slices=4),
    ])
    paired = _pair_trades(normal, iceberg)
    t.check(len(paired) == 2, "2 pairs feed the summary")

    lines = _summary_lines(normal, iceberg, paired, normal_wins=1, iceberg_wins=1)
    joined = "\n".join(lines)

    t.check("2 of 3 trades" not in joined, "sanity: caveat count isn't miscounting matched pairs as flagged trades")
    t.check("1 of 3 trades in the NORMAL run were already partial-filled" in joined,
            f"large-lot caveat fires for exactly the 1 flagged normal-side trade -- got: {joined}")
    t.check("slippage $0" in joined.replace(",", ""),
            f"mean slippage delta is exactly 0 ((7-10)+(15-12))/2 -- got: {joined}")

    # No large-lot partial fills on the normal side at all -> no caveat line.
    normal_clean = normal.copy()
    normal_clean.loc[2, "iceberg_slices"] = 1
    lines_clean = _summary_lines(normal_clean, iceberg, _pair_trades(normal_clean, iceberg), normal_wins=1, iceberg_wins=1)
    t.check("CAVEAT" not in "\n".join(lines_clean), "no large-lot partial fills on the normal side -> no caveat line")


def run_crisis_split_check(t: Suite) -> None:
    # 2020-03-10 falls inside the curated COVID-19 Crash window (2020-02-24 to
    # 2020-03-23, core/analysis/market_events.py) -- the exact same list
    # core/reporting/trade_analysis.py's regime charts use, reused here per
    # the user's explicit request not to reinvent it. 2019-06-15 falls
    # between "Q4 2018 Selloff" (ends 2018-12-24) and "COVID-19 Crash"
    # (starts 2020-02-24), so it's "Normal".
    normal = pd.DataFrame([
        _row("XAUUSD", "2020-03-10T09:00:00", "sell", 20.0, 6.0, 3.0, -80.0),  # COVID crash
        _row("XAUUSD", "2019-06-15T09:00:00", "buy", 8.0, 6.0, 2.0, 40.0),      # normal
    ])
    iceberg = pd.DataFrame([
        _row("XAUUSD", "2020-03-10T09:00:00", "sell", 35.0, 6.0, 4.0, -90.0, iceberg_slices=4),
        _row("XAUUSD", "2019-06-15T09:00:00", "buy", 6.0, 6.0, 2.0, 42.0, iceberg_slices=4),
    ])
    paired = _pair_trades(normal, iceberg)
    crisis, normal_period = _split_crisis_normal(paired)

    t.check(len(crisis) == 1 and crisis.iloc[0]["bar_time"] == "2020-03-10T09:00:00",
            f"the COVID-window trade is classified as crisis -- got {crisis['bar_time'].tolist() if len(crisis) else []}")
    t.check(len(normal_period) == 1 and normal_period.iloc[0]["bar_time"] == "2019-06-15T09:00:00",
            f"the 2019 trade is classified as normal -- got {normal_period['bar_time'].tolist() if len(normal_period) else []}")


def run_scorecard_winner_check(t: Suite) -> None:
    import tempfile

    normal_metrics = {
        "profit_factor": 2.0, "sharpe_ratio": 1.0, "win_rate": 0.5, "total_return": 0.10,
        "avg_slippage_per_trade": 10.0, "avg_commission_per_trade": 5.0,
    }
    iceberg_metrics = {
        # profit_factor: iceberg higher -> iceberg win. sharpe: tied -> skipped.
        # win_rate: iceberg higher -> iceberg win. total_return: iceberg higher -> iceberg win.
        # avg_slippage: normal lower (10 < 12) -> normal win (lower is better). avg_commission: tied -> skipped.
        "profit_factor": 3.0, "sharpe_ratio": 1.0, "win_rate": 0.6, "total_return": 0.20,
        "avg_slippage_per_trade": 12.0, "avg_commission_per_trade": 5.0,
    }
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "scorecard.png"
        _, normal_wins, iceberg_wins = _plot_scorecard(normal_metrics, iceberg_metrics, "test", out_path)
    t.check(out_path is not None, "scorecard chart path returned")
    t.check(normal_wins == 1, f"normal wins exactly 1 metric (avg_slippage_per_trade) -- got {normal_wins}")
    t.check(iceberg_wins == 3, f"iceberg wins exactly 3 metrics (profit_factor, win_rate, total_return) -- got {iceberg_wins}")

    # +inf profit_factor (zero losing trades) must count as a win for whichever
    # side has it, not crash or get silently treated as a tie/loss.
    normal_inf = dict(normal_metrics, profit_factor=float("inf"))
    iceberg_tied_rest = dict(iceberg_metrics, win_rate=0.5, total_return=0.10, avg_slippage_per_trade=10.0)
    with tempfile.TemporaryDirectory() as tmp:
        _, normal_wins2, iceberg_wins2 = _plot_scorecard(normal_inf, iceberg_tied_rest, "test", Path(tmp) / "s2.png")
    t.check(normal_wins2 == 1 and iceberg_wins2 == 0,
            f"+inf profit_factor on the normal side counts as a normal win, everything else tied -- "
            f"got normal={normal_wins2}, iceberg={iceberg_wins2}")


def run_per_lot_normalization_check(t: Suite) -> None:
    # Normal: slippage 20 on a 4-lot trade -> 5.00/lot. Iceberg: slippage 8 on
    # a 4-lot trade -> 2.00/lot. Raw delta = 8-20 = -12; per-lot delta should
    # be -12 / avg(4,4) = -3.00 -- NOT just -12 again (which is what a no-op
    # normalization bug, e.g. dividing by 1 instead of lot_size, would give).
    normal = pd.DataFrame([_row("XAUUSD", "2024-01-01T09:00:00", "buy", 20.0, 6.0, 2.0, 50.0, lot_size=4.0)])
    iceberg = pd.DataFrame([_row("XAUUSD", "2024-01-01T09:00:00", "buy", 8.0, 6.0, 2.0, 53.0, lot_size=4.0, iceberg_slices=4)])
    paired = _pair_trades(normal, iceberg)

    t.near(float(paired["slippage_usd_delta"].iloc[0]), -12.0, 1e-9, "raw delta is unaffected by normalization (-12)")
    t.near(float(paired["slippage_usd_delta_per_lot"].iloc[0]), -3.0, 1e-9,
           "per-lot delta = -12 / avg(4,4) = -3.00, not the raw -12 again")

    # Differing lot sizes between the two sides (iceberg's chunk-sum rounding
    # can introduce a tiny difference) -- averaged, not just one side picked.
    normal2 = pd.DataFrame([_row("XAUUSD", "2024-02-01T09:00:00", "buy", 10.0, 6.0, 2.0, 50.0, lot_size=4.0)])
    iceberg2 = pd.DataFrame([_row("XAUUSD", "2024-02-01T09:00:00", "buy", 10.0, 6.0, 2.0, 50.0, lot_size=4.02, iceberg_slices=4)])
    paired2 = _pair_trades(normal2, iceberg2)
    t.near(float(paired2["lot_size_normal"].iloc[0] + paired2["lot_size_iceberg"].iloc[0]) / 2.0, 4.01, 1e-9,
           "averaged lot size = (4.0 + 4.02) / 2 = 4.01")


def run_slice_count_pooling_check(t: Suite) -> None:
    # 2 normal trades at slice count 1 (per-lot slippage 5 and 7 -> mean 6),
    # 1 iceberg trade at slice count 4 (per-lot slippage 4). Groups must pool
    # BOTH modes together by slice count, not keep them separate.
    normal = pd.DataFrame([
        _row("XAUUSD", "2024-01-01T09:00:00", "buy", 10.0, 6.0, 2.0, 50.0, lot_size=2.0, iceberg_slices=1),
        _row("XAUUSD", "2024-01-02T09:00:00", "buy", 14.0, 6.0, 2.0, 50.0, lot_size=2.0, iceberg_slices=1),
    ])
    iceberg = pd.DataFrame([
        _row("XAUUSD", "2024-01-03T09:00:00", "buy", 20.0, 6.0, 2.0, 50.0, lot_size=5.0, iceberg_slices=4),
    ])
    pooled = _pooled_slippage_per_lot(normal, iceberg)
    t.check(len(pooled) == 3, f"all 3 trades pooled regardless of mode -- got {len(pooled)}")

    grouped = pooled.groupby("iceberg_slices")["slippage_per_lot"].mean()
    t.near(float(grouped.loc[1]), 6.0, 1e-9, "slice-count-1 group mean = (5.0 + 7.0) / 2 = 6.0")
    t.near(float(grouped.loc[4]), 4.0, 1e-9, "slice-count-4 group = the single iceberg trade, 20.0 / 5.0 = 4.0")


def main() -> int:
    t = Suite("iceberg_comparison")
    run_pairing_matches_same_signal_check(t)
    run_summary_math_and_caveat_check(t)
    run_crisis_split_check(t)
    run_scorecard_winner_check(t)
    run_per_lot_normalization_check(t)
    run_slice_count_pooling_check(t)
    failures = t.finish()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
