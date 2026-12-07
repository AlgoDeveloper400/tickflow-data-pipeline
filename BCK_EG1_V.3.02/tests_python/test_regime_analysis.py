"""Checks for core/reporting/regime_analysis.py -- market-regime tagging, per-regime stats and
drawdown-phase labelling. Uses synthetic daily bars (no tick data needed) whose volatility / trend
are known by construction, plus a hand-worked drawdown sequence.

    python tests_python/test_regime_analysis.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.reporting.regime_analysis as ra
from core.reporting.drawdown_recovery import _prep


def _bars(returns: np.ndarray) -> pd.DataFrame:
    close = 100.0 * np.exp(np.cumsum(returns))
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=len(returns), freq="D"), "close": close})


def main() -> int:
    failures = 0
    checks = 0

    def check(cond, what):
        nonlocal failures, checks
        checks += 1
        if not cond:
            failures += 1
            print(f"  FAIL: {what}")

    def near(got, want, what, tol=1e-9):
        check(abs(got - want) <= tol, f"{what} -- got {got!r}, expected {want!r}")

    # ---- volatility: 100 calm days (0.1%), 100 medium (1%), 100 wild (3%), alternating sign ----
    i = np.arange(300)
    sign = np.where(i % 2 == 0, 1.0, -1.0)
    size = np.where(i < 100, 0.001, np.where(i < 200, 0.01, 0.03)) * (1 + 0.05 * np.sin(i))
    bars = _bars(sign * size)
    lab = ra.classify_days(bars).set_index("date")
    day = lambda n: pd.Timestamp("2020-01-01") + pd.Timedelta(days=n)
    check(lab.loc[day(60), "vol_regime"] == "Low vol", "calm phase -> Low vol")
    check(lab.loc[day(150), "vol_regime"] == "Medium vol", "1% phase -> Medium vol")
    check(lab.loc[day(290), "vol_regime"] == "High vol", "3% phase -> High vol")
    check(pd.isna(lab.loc[day(10), "vol_regime"]), "no label before 20 days of history")
    check(pd.isna(lab.loc[day(0), "trend_regime"]), "no trend label on the first day")

    # ---- no look-ahead: wrecking the LAST close cannot change that same day's label ----
    wrecked = bars.copy()
    wrecked.loc[wrecked.index[-1], "close"] *= 10.0
    lab2 = ra.classify_days(wrecked).set_index("date")
    last = bars["date"].iloc[-1]
    check(lab2.loc[last, "vol_regime"] == lab.loc[last, "vol_regime"], "a day's vol label ignores that day's own close")
    check(lab2.loc[last, "trend_regime"] == lab.loc[last, "trend_regime"], "a day's trend label ignores that day's own close")

    # ---- holes in the data: a return across a >5-day hole is not a daily move ----
    gdates = list(pd.date_range("2020-01-01", periods=150, freq="D")) + list(pd.date_range("2020-09-01", periods=150, freq="D"))  # ~4-month hole
    gsize = 0.01 * (1 + 0.05 * np.sin(np.arange(300)))
    gbars = pd.DataFrame({"date": gdates, "close": 100.0 * np.exp(np.cumsum(np.where(np.arange(300) % 2 == 0, 1.0, -1.0) * gsize))})
    glab = ra.classify_days(gbars).set_index("date")
    first_after = pd.Timestamp("2020-09-01")
    check(pd.isna(glab.loc[first_after, "vol_regime"]), "first bar after a hole is unlabelled (old regime would be stale)")
    check(pd.isna(glab.loc[first_after + pd.Timedelta(days=15), "vol_regime"]), "vol window that spans the hole stays unlabelled")
    check(pd.notna(glab.loc[first_after + pd.Timedelta(days=30), "vol_regime"]), "vol labelled again once its window clears the hole")
    check(pd.isna(glab.loc[first_after + pd.Timedelta(days=60), "trend_regime"]), "trend window (60 bars) still spans the hole")
    check(pd.notna(glab.loc[first_after + pd.Timedelta(days=75), "trend_regime"]), "trend labelled again after 60 clean bars")
    weekend = pd.DataFrame({"date": [d for d in pd.date_range("2020-01-01", periods=200, freq="D") if d.weekday() < 5],
                            "close": 100.0})
    weekend["close"] = 100.0 * np.exp(np.cumsum(0.005 * np.sin(np.arange(len(weekend)))))
    wl = ra.classify_days(weekend)
    check(wl["vol_regime"].notna().sum() > 100, "ordinary weekend gaps do not blank the labels")

    # ---- trend ----
    up = ra.classify_days(_bars(0.01 + 0.001 * np.sin(i))).set_index("date")
    down = ra.classify_days(_bars(-0.01 + 0.001 * np.sin(i))).set_index("date")
    flat = ra.classify_days(_bars(0.001 * np.sin(0.7 * i))).set_index("date")
    check(up.loc[day(200), "trend_regime"] == "Uptrend", "steady rise -> Uptrend")
    check(down.loc[day(200), "trend_regime"] == "Downtrend", "steady fall -> Downtrend")
    check(flat.loc[day(200), "trend_regime"] == "Sideways", "oscillation around zero -> Sideways")

    # ---- tagging trades (fake bar source: AAA has bars, BBB has none) ----
    real_loader = ra.load_daily_bars
    ra.load_daily_bars = lambda sym, build_if_missing=True: bars if sym == "AAA" else None
    try:
        trades = pd.DataFrame({
            "date": [day(70), day(290), day(150), day(70)],
            "symbol": ["AAA", "AAA", "AAA", "BBB"],
            "pnl": [10.0, -5.0, 7.0, 3.0],
            "direction": ["long", "short", "long", "long"],
        })
        tagged, missing = ra.tag_trades(_prep(trades))
        by = {(r.symbol, r.pnl): r for r in tagged.itertuples()}
        check(by[("AAA", 10.0)].vol_regime == "Low vol", "trade on calm day tagged Low vol")
        check(by[("AAA", -5.0)].vol_regime == "High vol", "trade on wild day tagged High vol")
        check(by[("AAA", 7.0)].vol_regime == "Medium vol", "trade on medium day tagged Medium vol")
        check(missing == ["BBB"], f"symbol without bars is reported, got {missing}")
        check(pd.isna(by[("BBB", 3.0)].vol_regime), "trade on a symbol without bars stays untagged")

        # candle files are read from parquet with microsecond timestamps; trades carry nanoseconds
        us_bars = bars.assign(date=bars["date"].astype("datetime64[us]"))
        ra.load_daily_bars = lambda sym, build_if_missing=True: us_bars if sym == "AAA" else None
        tagged_us, _ = ra.tag_trades(_prep(trades))
        check(tagged_us.loc[tagged_us["symbol"] == "AAA", "vol_regime"].notna().all(), "microsecond candle dates still tag the trades")
        ra.load_daily_bars = lambda sym, build_if_missing=True: bars if sym == "AAA" else None

        # ---- charts get written, and a placeholder when nothing can be tagged ----
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            many = pd.DataFrame({
                "date": [day(70 + k) for k in range(120)],
                "symbol": "AAA",
                "pnl": [(5.0 if k % 3 else -4.0) for k in range(120)],
                "direction": ["long" if k % 2 else "short" for k in range(120)],
            })
            res = ra.plot_regime_analysis(many, "AAA", out)
            check(res is not None and res["profitability_chart"].exists() and res["drawdown_map_chart"].exists(), "both charts written")
            check((out / "AAA_regime_profitability.csv").exists(), "profitability csv written")
            check((out / "AAA_regime_drawdown_map.csv").exists(), "drawdown map csv written")
            stats = pd.read_csv(out / "AAA_regime_profitability.csv")
            check(int(stats.loc[stats["dimension"] == "volatility", "trades"].sum()) == 120, "every trade lands in exactly one vol regime")
            res2 = ra.plot_regime_analysis(many.assign(symbol="BBB"), "BBB", out)
            check(res2 is not None and res2["profitability_chart"].exists() and res2["drawdown_map_chart"].exists(), "placeholder charts when no price data")
            check(ra.plot_regime_analysis(pd.DataFrame(columns=["date", "pnl", "symbol"]), "NONE", out) is None, "empty -> None")
    finally:
        ra.load_daily_bars = real_loader

    # ---- per-regime statistics, worked by hand ----
    df = pd.DataFrame({
        "vol_regime": ["Low vol", "Low vol", "Low vol", "High vol", "High vol"],
        "pnl": [10.0, 20.0, -6.0, -30.0, 10.0],
    })
    s = ra.regime_stats(df, "vol_regime", ra.VOL_ORDER).set_index("regime")
    check(s.loc["Low vol", "trades"] == 3 and s.loc["Medium vol", "trades"] == 0 and s.loc["High vol", "trades"] == 2, "trade counts")
    near(s.loc["Low vol", "avg_pnl_usd"], 8.0, "Low vol avg (10 + 20 - 6) / 3")
    near(s.loc["Low vol", "win_rate_pct"], 200.0 / 3.0, "Low vol win rate 2/3", 1e-9)
    near(s.loc["Low vol", "profit_factor"], 30.0 / 6.0, "Low vol profit factor 30 / 6")
    near(s.loc["High vol", "total_pnl_usd"], -20.0, "High vol total")
    near(s.loc["High vol", "profit_factor"], 10.0 / 30.0, "High vol profit factor 10 / 30")
    near(s.loc["Low vol", "share_of_profit_pct"], 24.0 / 4.0 * 100.0, "share of profit 24 of a 4 total", 1e-9)

    # ---- drawdown phases: equity 100, 60, 40, 70, 120, 110 ----
    seq = _prep(pd.DataFrame({
        "date": [f"2024-01-0{d}" for d in range(1, 7)],
        "pnl": [100.0, -40.0, -20.0, 30.0, 50.0, -10.0],
    }))
    check(ra.phase_labels(seq).tolist() == ["other", "decline", "decline", "recovery", "recovery", "decline"],
          f"phases, got {ra.phase_labels(seq).tolist()}")

    print(f"regime_analysis: {checks - failures}/{checks} checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
