"""Data agent: fetch, normalize, and validate OHLCV market candles."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Final

import pandas as pd

from agents.market_data_provider import ProviderError, build_market_data_provider
from core.config import Settings
from core.logger import EVENT_DATA_FETCH, EVENT_ERROR, get_logger, log_event


REQUIRED_COLUMNS: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")
STANDARD_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "symbol",
    "timeframe",
)
CACHE_TTL_SECONDS: Final[int] = 45
_MARKET_DATA_CACHE: dict[tuple[str, str, str], tuple[float, pd.DataFrame]] = {}


class DataAgentError(RuntimeError):
    """Raised when market data fetch/validation fails."""


@dataclass(frozen=True)
class DataFetchResult:
    symbol: str
    timeframe: str
    dataframe: pd.DataFrame


def suggest_symbols(settings: Settings, user_text: str, max_items: int = 6) -> list[str]:
    try:
        provider = build_market_data_provider(settings)
        return provider.suggest_symbols(user_text, max_items=max_items)
    except ProviderError:
        return []


def get_default_watchlist(settings: Settings) -> list[str]:
    try:
        provider = build_market_data_provider(settings)
        return provider.default_watchlist()
    except ProviderError:
        return list(settings.market_watchlist)


def _normalize_ohlcv(raw_df: pd.DataFrame, symbol: str, timeframe: str) -> pd.DataFrame:
    if raw_df.empty:
        raise DataAgentError("No market data returned (empty dataframe).")

    df = raw_df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            str(col[0]).lower() if isinstance(col, tuple) else str(col).lower() for col in df.columns
        ]
    else:
        df.columns = [str(col).lower() for col in df.columns]

    rename_map = {
        "adj close": "adj_close",
        "datetime": "timestamp",
        "date": "timestamp",
    }
    df = df.rename(columns=rename_map)

    if "timestamp" not in df.columns:
        df = df.reset_index()
        df.columns = [str(col).lower() for col in df.columns]
        if "datetime" in df.columns:
            df = df.rename(columns={"datetime": "timestamp"})
        elif "date" in df.columns:
            df = df.rename(columns={"date": "timestamp"})
        elif "index" in df.columns:
            df = df.rename(columns={"index": "timestamp"})

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataAgentError(f"Missing required OHLCV fields: {missing}")

    if "timestamp" not in df.columns:
        raise DataAgentError("Missing timestamp field after normalization.")

    out = df[["timestamp", *REQUIRED_COLUMNS]].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out = out.dropna(subset=["timestamp"])

    for col in REQUIRED_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=list(REQUIRED_COLUMNS))
    out = out.sort_values("timestamp").reset_index(drop=True)

    if out.empty:
        raise DataAgentError("All rows dropped during normalization/validation.")

    out["symbol"] = symbol.upper()
    out["timeframe"] = timeframe

    return out[list(STANDARD_COLUMNS)]


def fetch_market_data(
    settings: Settings,
    *,
    symbol: str,
    timeframe: str,
    retries: int = 3,
    retry_delay_seconds: float = 1.5,
) -> DataFetchResult:
    """Fetch OHLCV candles with retry, validation, and normalized schema."""
    logger = get_logger(settings)
    symbol_norm = symbol.upper()

    if timeframe not in settings.supported_timeframes:
        raise DataAgentError(
            f"Unsupported timeframe '{timeframe}'. Allowed: {settings.supported_timeframes}"
        )

    try:
        provider = build_market_data_provider(settings)
    except ProviderError as exc:
        raise DataAgentError(str(exc)) from exc

    cache_key = (settings.market_data_provider, symbol_norm, timeframe)
    now = time.time()
    cached = _MARKET_DATA_CACHE.get(cache_key)
    if cached is not None:
        cached_at, cached_df = cached
        age = now - cached_at
        if age <= CACHE_TTL_SECONDS:
            log_event(
                settings,
                logger,
                event=EVENT_DATA_FETCH,
                message="Market data cache hit",
                payload={
                    "symbol": symbol_norm,
                    "provider": settings.market_data_provider,
                    "timeframe": timeframe,
                    "rows": int(len(cached_df)),
                    "cache_age_seconds": round(age, 3),
                },
            )
            return DataFetchResult(symbol=symbol_norm, timeframe=timeframe, dataframe=cached_df.copy())

    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            provider_result = provider.fetch_ohlcv(symbol=symbol_norm, timeframe=timeframe)
            normalized_df = _normalize_ohlcv(
                provider_result.dataframe,
                symbol=provider_result.provider_symbol,
                timeframe=timeframe,
            )
            _MARKET_DATA_CACHE[cache_key] = (time.time(), normalized_df.copy())

            log_event(
                settings,
                logger,
                event=EVENT_DATA_FETCH,
                message="Market data fetched and normalized",
                payload={
                    "symbol": symbol_norm,
                    "provider": settings.market_data_provider,
                    "provider_symbol": provider_result.provider_symbol,
                    "timeframe": timeframe,
                    "rows": int(len(normalized_df)),
                    "attempt": attempt,
                    "cache_ttl_seconds": CACHE_TTL_SECONDS,
                },
            )

            return DataFetchResult(
                symbol=provider_result.provider_symbol,
                timeframe=timeframe,
                dataframe=normalized_df,
            )
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(retry_delay_seconds)
                continue

    message = (
        f"Failed to fetch market data for symbol={symbol_norm}, timeframe={timeframe} "
        f"after {retries} attempts."
    )

    log_event(
        settings,
        logger,
        event=EVENT_ERROR,
        message=message,
        payload={
            "symbol": symbol_norm,
            "provider": settings.market_data_provider,
            "timeframe": timeframe,
            "retries": retries,
            "error": str(last_error),
        },
        severity="ERROR",
    )

    raise DataAgentError(message) from last_error
