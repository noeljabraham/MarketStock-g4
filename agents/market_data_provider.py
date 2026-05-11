"""Market-data provider adapters for OHLCV + symbol discovery."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Final

import pandas as pd
import requests

from core.config import Settings


YFINANCE_TIMEFRAME_TO_INTERVAL: Final[dict[str, str]] = {
    "15m": "15m",
    "1h": "1h",
    "1d": "1d",
}

FINNHUB_TIMEFRAME_TO_RESOLUTION: Final[dict[str, str]] = {
    "15m": "15",
    "1h": "60",
    "1d": "D",
}

TIMEFRAME_TO_PERIOD: Final[dict[str, str]] = {
    "15m": "60d",
    "1h": "730d",
    "1d": "max",
}


class ProviderError(RuntimeError):
    """Raised when provider call fails."""


@dataclass(frozen=True)
class ProviderFetchResult:
    provider_symbol: str
    dataframe: pd.DataFrame


class MarketDataProvider(ABC):
    @abstractmethod
    def fetch_ohlcv(self, *, symbol: str, timeframe: str) -> ProviderFetchResult:
        raise NotImplementedError

    @abstractmethod
    def suggest_symbols(self, user_text: str, max_items: int = 6) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def default_watchlist(self) -> list[str]:
        raise NotImplementedError


class YFinanceProvider(MarketDataProvider):
    symbol_aliases: Final[dict[str, str]] = {
        "NIFTY": "^NSEI",
        "NIFTY50": "^NSEI",
        "NIFTY 50": "^NSEI",
        "NIFTY 50 INDEX": "^NSEI",
        "BANKNIFTY": "^NSEBANK",
        "NIFTY BANK": "^NSEBANK",
        "SENSEX": "^BSESN",
    }
    symbol_hints: Final[dict[str, list[str]]] = {
        "ICICI": ["ICICIBANK.NS", "ICICIBANK.BO", "ICICIGI.NS", "ICICIPRULI.NS"],
        "RELIANCE": ["RELIANCE.NS", "RELIANCE.BO"],
        "TCS": ["TCS.NS", "TCS.BO"],
        "INFY": ["INFY.NS", "INFY.BO"],
        "HDFCBANK": ["HDFCBANK.NS", "HDFCBANK.BO"],
        "SBI": ["SBIN.NS", "SBIN.BO"],
        "NIFTY": ["^NSEI"],
        "SENSEX": ["^BSESN"],
    }

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def normalize_symbol(self, symbol: str) -> str:
        raw = symbol.strip().upper()
        compact = raw.replace(" ", "")

        if raw in self.symbol_aliases:
            return self.symbol_aliases[raw]
        if compact in self.symbol_aliases:
            return self.symbol_aliases[compact]

        if " " in raw:
            raise ProviderError(
                f"Unsupported symbol format '{symbol}'. "
                "Use Yahoo symbol format (e.g., ^NSEI, ^BSESN, RELIANCE.NS, TCS.NS)."
            )
        return raw

    def fetch_ohlcv(self, *, symbol: str, timeframe: str) -> ProviderFetchResult:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise ProviderError(
                "yfinance is not installed. Install dependencies with: pip install -r requirements.txt"
            ) from exc

        if timeframe not in YFINANCE_TIMEFRAME_TO_INTERVAL:
            raise ProviderError(f"Unsupported timeframe '{timeframe}' for yfinance.")

        yf_symbol = self.normalize_symbol(symbol)
        raw_df = yf.download(
            tickers=yf_symbol,
            period=TIMEFRAME_TO_PERIOD[timeframe],
            interval=YFINANCE_TIMEFRAME_TO_INTERVAL[timeframe],
            progress=False,
            auto_adjust=False,
            threads=False,
            group_by="column",
        )
        return ProviderFetchResult(provider_symbol=yf_symbol, dataframe=raw_df)

    def suggest_symbols(self, user_text: str, max_items: int = 6) -> list[str]:
        q = user_text.strip().upper()
        if not q:
            return []

        out: list[str] = []
        for key, value in self.symbol_aliases.items():
            if q == key or q in key:
                out.append(value)
        for key, values in self.symbol_hints.items():
            if q == key or q in key or key in q:
                out.extend(values)
        if "." not in q and "^" not in q and " " not in q:
            out.extend([f"{q}.NS", f"{q}.BO"])

        seen: set[str] = set()
        deduped: list[str] = []
        for symbol in out:
            if symbol not in seen:
                seen.add(symbol)
                deduped.append(symbol)
            if len(deduped) >= max_items:
                break
        return deduped

    def default_watchlist(self) -> list[str]:
        return list(self.settings.market_watchlist)


class FinnhubProvider(MarketDataProvider):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if not settings.finnhub_api_key:
            raise ProviderError("FINNHUB_API_KEY is required when MARKET_DATA_PROVIDER=finnhub.")

    def fetch_ohlcv(self, *, symbol: str, timeframe: str) -> ProviderFetchResult:
        if timeframe not in FINNHUB_TIMEFRAME_TO_RESOLUTION:
            raise ProviderError(f"Unsupported timeframe '{timeframe}' for finnhub.")

        resolution = FINNHUB_TIMEFRAME_TO_RESOLUTION[timeframe]
        now = int(pd.Timestamp.utcnow().timestamp())
        if timeframe == "15m":
            lookback_seconds = 60 * 60 * 24 * 60
        elif timeframe == "1h":
            lookback_seconds = 60 * 60 * 24 * 365 * 2
        else:
            lookback_seconds = 60 * 60 * 24 * 365 * 10

        payload = {
            "symbol": symbol.strip().upper(),
            "resolution": resolution,
            "from": now - lookback_seconds,
            "to": now,
            "token": self.settings.finnhub_api_key,
        }
        try:
            resp = requests.get(
                "https://finnhub.io/api/v1/stock/candle",
                params=payload,
                timeout=20,
            )
            resp.raise_for_status()
            body = resp.json()
        except requests.RequestException as exc:
            raise ProviderError(f"Finnhub request failed: {exc}") from exc

        if body.get("s") != "ok":
            raise ProviderError(f"Finnhub returned no usable candle data for {symbol}.")

        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(body.get("t", []), unit="s", utc=True),
                "open": body.get("o", []),
                "high": body.get("h", []),
                "low": body.get("l", []),
                "close": body.get("c", []),
                "volume": body.get("v", []),
            }
        )
        return ProviderFetchResult(provider_symbol=symbol.strip().upper(), dataframe=df)

    def suggest_symbols(self, user_text: str, max_items: int = 6) -> list[str]:
        q = user_text.strip().upper()
        if not q:
            return []
        watchlist = self.default_watchlist()
        return [s for s in watchlist if q in s][:max_items]

    def default_watchlist(self) -> list[str]:
        return list(self.settings.market_watchlist)


def build_market_data_provider(settings: Settings) -> MarketDataProvider:
    provider = settings.market_data_provider.lower().strip()
    if provider == "yfinance":
        return YFinanceProvider(settings)
    if provider == "finnhub":
        return FinnhubProvider(settings)
    raise ProviderError(
        f"Unsupported MARKET_DATA_PROVIDER='{settings.market_data_provider}'. "
        "Allowed: yfinance, finnhub."
    )
