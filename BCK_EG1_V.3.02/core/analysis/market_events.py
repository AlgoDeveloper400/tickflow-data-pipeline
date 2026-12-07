"""Curated list of major market crashes / geopolitical shocks, 2017-2026.

Static reference data (like holidays/news), sourced from Wikipedia's "List of
stock market crashes and bear markets" plus well-documented crypto-specific
events (relevant since BTCUSD is a traded symbol). Used to label each 3-month
quarter a backtest spans as a known crisis period or "Normal".
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class MarketEvent:
    name: str
    start: date
    end: date
    description: str


MARKET_EVENTS: list[MarketEvent] = [
    MarketEvent("Dot-com Crash", date(2000, 3, 10), date(2002, 10, 9), "Nasdaq fell ~78% peak to trough"),
    MarketEvent("9/11 Attacks", date(2001, 9, 11), date(2001, 9, 21), "Markets closed, then sharp selloff on reopen"),
    MarketEvent("2002 Accounting Scandals Selloff", date(2002, 6, 1), date(2002, 10, 9), "Enron/WorldCom fallout, broad equity decline"),
    MarketEvent("Global Financial Crisis", date(2007, 10, 9), date(2009, 3, 9), "Lehman collapse, S&P 500 -57% peak to trough"),
    MarketEvent("2010 Flash Crash", date(2010, 5, 6), date(2010, 5, 6), "DJIA fell ~9% intraday in minutes"),
    MarketEvent("European Sovereign Debt Crisis", date(2011, 7, 1), date(2012, 9, 30), "Greece crisis, US credit downgrade"),
    MarketEvent("2015 China Black Monday", date(2015, 8, 18), date(2015, 8, 25), "Shanghai crash triggered global selloff"),
    MarketEvent("2016 Oil/Yuan Selloff", date(2016, 1, 4), date(2016, 2, 11), "Oil price collapse, Chinese yuan devaluation fears"),
    MarketEvent("Brexit Vote Shock", date(2016, 6, 23), date(2016, 6, 27), "UK EU referendum result, GBP and equity shock"),
    MarketEvent("2018 Crypto Winter", date(2018, 1, 6), date(2018, 12, 15), "BTC fell from ~$20k ATH to ~$3.2k"),
    MarketEvent("Volmageddon", date(2018, 2, 5), date(2018, 2, 9), "VIX spike, XIV collapse"),
    MarketEvent("Q4 2018 Selloff", date(2018, 9, 20), date(2018, 12, 24), "S&P 500 -19.7% into Christmas Eve"),
    MarketEvent("COVID-19 Crash", date(2020, 2, 24), date(2020, 3, 23), "S&P 500 -34%, BTC -50%+ in March"),
    MarketEvent("2021 May Crypto Crash", date(2021, 5, 12), date(2021, 7, 20), "China mining ban, BTC -50%+"),
    MarketEvent("Russia-Ukraine War Shock", date(2022, 2, 16), date(2022, 3, 24), "MOEX -43.6%, global risk-off"),
    MarketEvent("2022 Rate-Hike Bear Market", date(2022, 1, 3), date(2022, 10, 31), "S&P 500 -27.6%, DJIA -18.8%"),
    MarketEvent("FTX Collapse / Crypto Winter", date(2022, 11, 6), date(2022, 12, 31), "FTX bankruptcy, BTC multi-year lows"),
    MarketEvent("2023 Banking Crisis", date(2023, 3, 8), date(2023, 3, 24), "SVB and Credit Suisse collapse"),
    MarketEvent("2024 China Stock Crash", date(2024, 2, 2), date(2024, 2, 8), "Shanghai Composite -26.3%"),
    MarketEvent("2024 Yen Carry Trade Unwind", date(2024, 8, 1), date(2024, 8, 9), "Nikkei 225 -12.4% single day"),
    MarketEvent("2025 Tariff Crash", date(2025, 4, 2), date(2025, 4, 7), "Trump tariff shock, S&P 500 -23%"),
    MarketEvent(
        "2026 Iran War Oil Shock",
        date(2026, 2, 28),
        date(2026, 12, 31),
        "US-Iran war, Strait of Hormuz closure, Brent crude $67->$120+/bbl, DJIA -800pts single day. "
        "Still ongoing/unresolved as of Aug 2026 — end date is a placeholder, revisit and update once resolved.",
    ),
]


def events_overlapping(start: date, end: date) -> list[MarketEvent]:
    return [e for e in MARKET_EVENTS if e.start <= end and e.end >= start]


def quarter_bounds(year: int, quarter: int) -> tuple[date, date]:
    start_month = (quarter - 1) * 3 + 1
    start = date(year, start_month, 1)
    end_month = start_month + 2
    end_year = year
    if end_month > 12:
        end_month -= 12
        end_year += 1
    # last day of end_month
    if end_month == 12:
        end = date(end_year, 12, 31)
    else:
        end = date(end_year, end_month + 1, 1)
        end = date(end.year, end.month, 1)
        from datetime import timedelta
        end = end - timedelta(days=1)
    return start, end


def label_quarter(year: int, quarter: int) -> str:
    """Known event name if one overlaps this quarter, else 'Normal'."""
    start, end = quarter_bounds(year, quarter)
    overlapping = events_overlapping(start, end)
    if not overlapping:
        return "Normal"
    return " / ".join(e.name for e in overlapping)
