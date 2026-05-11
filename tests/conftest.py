from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest


@pytest.fixture
def sample_ohlcv_bullish() -> pd.DataFrame:
    rows = []
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    price = 100.0
    for i in range(140):
        o = price
        h = o + 1.2
        l = o - 0.8
        c = o + 0.35
        v = 1000 + (i * 6)
        rows.append(
            {
                "timestamp": start + timedelta(hours=i),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "symbol": "AAPL",
                "timeframe": "1h",
            }
        )
        price = c
    return pd.DataFrame(rows)


@pytest.fixture
def sample_ohlcv_bearish() -> pd.DataFrame:
    rows = []
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    price = 200.0
    for i in range(140):
        o = price
        h = o + 0.8
        l = o - 1.2
        c = o - 0.3
        v = 1300 + (i * 3)
        rows.append(
            {
                "timestamp": start + timedelta(hours=i),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "symbol": "MSFT",
                "timeframe": "1h",
            }
        )
        price = c
    return pd.DataFrame(rows)


@pytest.fixture
def sample_ohlcv_choppy() -> pd.DataFrame:
    rows = []
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    price = 150.0
    for i in range(140):
        swing = 0.4 if i % 2 == 0 else -0.35
        o = price
        c = o + swing
        h = max(o, c) + 0.6
        l = min(o, c) - 0.6
        v = 900 + ((i % 5) * 30)
        rows.append(
            {
                "timestamp": start + timedelta(hours=i),
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "symbol": "TSLA",
                "timeframe": "1h",
            }
        )
        price = c
    return pd.DataFrame(rows)
