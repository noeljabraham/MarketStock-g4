"""Centralized runtime configuration and startup validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from typing import Iterable

import requests
from dotenv import load_dotenv


VALID_TIMEFRAMES = {"15m", "1h", "1d"}


@dataclass(frozen=True)
class Settings:
    market_data_provider: str
    finnhub_api_key: str
    market_watchlist: tuple[str, ...]

    ollama_base_url: str
    ollama_model: str

    default_symbol: str
    default_timeframe: str
    supported_timeframes: tuple[str, ...]

    ema20_window: int
    ema50_window: int
    rsi14_window: int
    macd_fast: int
    macd_slow: int
    macd_signal: int

    min_risk_reward: float
    max_position_risk_pct: float

    db_path: Path
    log_path: Path

    validate_model_on_startup: bool

    enforce_localhost_only: bool
    api_host: str
    api_port: int
    streamlit_host: str
    streamlit_port: int
    dashboard_auth_enabled: bool
    dashboard_password: str


def _env(name: str, default: str | None = None, required: bool = False) -> str:
    value = os.getenv(name, default)
    if required and (value is None or str(value).strip() == ""):
        raise ValueError(f"Missing required environment variable: {name}")
    return "" if value is None else str(value).strip()


def _to_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_timeframes(raw: str) -> tuple[str, ...]:
    parts = tuple(x.strip() for x in raw.split(",") if x.strip())
    if not parts:
        raise ValueError("SUPPORTED_TIMEFRAMES cannot be empty")
    unsupported = [t for t in parts if t not in VALID_TIMEFRAMES]
    if unsupported:
        raise ValueError(
            f"Unsupported timeframe(s): {unsupported}. Allowed: {sorted(VALID_TIMEFRAMES)}"
        )
    return parts


def _parse_watchlist(raw: str) -> tuple[str, ...]:
    parts = tuple(x.strip().upper() for x in raw.split(",") if x.strip())
    if not parts:
        raise ValueError("MARKET_WATCHLIST cannot be empty")
    return parts


def load_settings() -> Settings:
    load_dotenv(override=False)

    supported_timeframes = _parse_timeframes(_env("SUPPORTED_TIMEFRAMES", "15m,1h,1d"))
    default_timeframe = _env("DEFAULT_TIMEFRAME", "1h", required=True)

    if default_timeframe not in supported_timeframes:
        raise ValueError(
            "DEFAULT_TIMEFRAME must be one of SUPPORTED_TIMEFRAMES. "
            f"Got: {default_timeframe}; allowed: {supported_timeframes}"
        )

    return Settings(
        market_data_provider=_env("MARKET_DATA_PROVIDER", "yfinance", required=True).lower(),
        finnhub_api_key=_env("FINNHUB_API_KEY", ""),
        market_watchlist=_parse_watchlist(
            _env("MARKET_WATCHLIST", "AAPL,MSFT,NVDA,AMZN,^NSEI,RELIANCE.NS,TCS.NS")
        ),
        ollama_base_url=_env("OLLAMA_BASE_URL", "http://127.0.0.1:11434", required=True),
        ollama_model=_env("OLLAMA_MODEL", required=True),
        default_symbol=_env("DEFAULT_SYMBOL", "AAPL", required=True),
        default_timeframe=default_timeframe,
        supported_timeframes=supported_timeframes,
        ema20_window=int(_env("EMA20_WINDOW", "20", required=True)),
        ema50_window=int(_env("EMA50_WINDOW", "50", required=True)),
        rsi14_window=int(_env("RSI14_WINDOW", "14", required=True)),
        macd_fast=int(_env("MACD_FAST", "12", required=True)),
        macd_slow=int(_env("MACD_SLOW", "26", required=True)),
        macd_signal=int(_env("MACD_SIGNAL", "9", required=True)),
        min_risk_reward=float(_env("MIN_RISK_REWARD", "1.5", required=True)),
        max_position_risk_pct=float(_env("MAX_POSITION_RISK_PCT", "1.0", required=True)),
        db_path=Path(_env("DB_PATH", "database/trading.db", required=True)),
        log_path=Path(_env("LOG_PATH", "logs/system.log", required=True)),
        validate_model_on_startup=_to_bool(_env("VALIDATE_MODEL_ON_STARTUP", "true")),
        enforce_localhost_only=_to_bool(_env("ENFORCE_LOCALHOST_ONLY", "true")),
        api_host=_env("API_HOST", "127.0.0.1", required=True),
        api_port=int(_env("API_PORT", "8000", required=True)),
        streamlit_host=_env("STREAMLIT_HOST", "127.0.0.1", required=True),
        streamlit_port=int(_env("STREAMLIT_PORT", "8501", required=True)),
        dashboard_auth_enabled=_to_bool(_env("DASHBOARD_AUTH_ENABLED", "false")),
        dashboard_password=_env("DASHBOARD_PASSWORD", ""),
    )


def validate_ollama_model(settings: Settings) -> None:
    tags_url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"

    try:
        response = requests.get(tags_url, timeout=5)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {settings.ollama_base_url}. "
            "Ensure Ollama service is running."
        ) from exc

    data = response.json()
    models: Iterable[dict] = data.get("models", [])
    model_names = {m.get("name", "") for m in models}

    if settings.ollama_model not in model_names:
        raise RuntimeError(
            f"Configured model '{settings.ollama_model}' not found in Ollama tags: "
            f"{sorted(model_names)}"
        )


def validate_startup(settings: Settings) -> None:
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    settings.log_path.parent.mkdir(parents=True, exist_ok=True)

    if settings.market_data_provider not in {"yfinance", "finnhub"}:
        raise ValueError("MARKET_DATA_PROVIDER must be either 'yfinance' or 'finnhub'.")
    if settings.market_data_provider == "finnhub" and not settings.finnhub_api_key:
        raise ValueError("FINNHUB_API_KEY is required when MARKET_DATA_PROVIDER=finnhub.")

    if settings.dashboard_auth_enabled and not settings.dashboard_password:
        raise ValueError("DASHBOARD_AUTH_ENABLED=true requires DASHBOARD_PASSWORD to be set.")

    if settings.validate_model_on_startup:
        validate_ollama_model(settings)
