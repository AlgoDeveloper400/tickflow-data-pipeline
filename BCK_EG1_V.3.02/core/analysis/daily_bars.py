"""Daily candles per symbol, read from the candle store.

OPTIONAL. The daily candles are not part of this repository's sample data. If you have built them from the
tick files yourself, they are expected at
    <data>/Candle Data/1D/<SYMBOL>/<SYMBOL>_daily_candles.parquet
This module only reads them, so a chart or analysis never has to scan ticks. The folder is found
next to tick_root (data/Candle Data); set CANDLE_OUTPUT to point somewhere else. Without them, the
regime charts are simply skipped.

Gaps are real: a day with no ticks has no row. Nothing here fills them -- callers that use rolling
windows must check the calendar gaps themselves (see regime_analysis.classify_days).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from core.config.config_loader import get_paths

_WARNED: set[str] = set()


def candle_root() -> Path:
    env = os.environ.get("CANDLE_OUTPUT")
    return Path(env) if env else Path(get_paths()["tick_root"]).parent / "Candle Data"


def load_daily_bars(symbol: str, build_if_missing: bool = True) -> pd.DataFrame | None:
    """Daily bars (date, open, high, low, close) for `symbol`, oldest first, or None if the candle
    file does not exist yet. (`build_if_missing` is kept only so older callers keep working; this
    module never builds anything -- build the candles first.)"""
    path = candle_root() / "1D" / symbol / f"{symbol}_daily_candles.parquet"
    if not path.exists():
        if symbol not in _WARNED:
            _WARNED.add(symbol)
            print(f"No daily candles for {symbol} at {path} (optional; "
                  f"regime charts are skipped without them)", flush=True)
        return None
    df = pd.read_parquet(path)
    if df.empty:
        return None
    df = df.rename(columns={"DateTime": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close"})
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")  # parquet stores microseconds; trades use ns
    return df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
