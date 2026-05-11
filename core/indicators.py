"""Technical indicator engine for EMA/RSI/MACD/ATR/volume/SR/trend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from core.config import Settings


REQUIRED_OHLCV = ("open", "high", "low", "close", "volume")


class IndicatorError(RuntimeError):
    """Raised when indicator calculation prerequisites are not met."""


@dataclass(frozen=True)
class IndicatorResult:
    dataframe: pd.DataFrame
    snapshot: dict[str, Any]


def _validate_input(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_OHLCV if c not in df.columns]
    if missing:
        raise IndicatorError(f"Missing required columns for indicators: {missing}")
    if len(df) < 60:
        raise IndicatorError("Insufficient candles for indicator calculation. Need at least 60 rows.")


def _ema(series: pd.Series, window: int) -> pd.Series:
    return series.ewm(span=window, adjust=False).mean()


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def _macd(close: pd.Series, fast: int, slow: int, signal: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd_line = ema_fast - ema_slow
    macd_signal = macd_line.ewm(span=signal, adjust=False).mean()
    macd_hist = macd_line - macd_signal
    return macd_line, macd_signal, macd_hist


def _atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_prev_close = (df["high"] - df["close"].shift(1)).abs()
    low_prev_close = (df["low"] - df["close"].shift(1)).abs()

    tr = pd.concat([high_low, high_prev_close, low_prev_close], axis=1).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def _support_resistance(df: pd.DataFrame, lookback: int = 20) -> tuple[float, float]:
    window = df.tail(lookback)
    support = float(window["low"].min())
    resistance = float(window["high"].max())
    return support, resistance


def _classify_trend(df: pd.DataFrame) -> str:
    ema20 = df["ema20"]
    ema50 = df["ema50"]

    slope20 = ema20.iloc[-1] - ema20.iloc[-5]
    slope50 = ema50.iloc[-1] - ema50.iloc[-5]

    if ema20.iloc[-1] > ema50.iloc[-1] and slope20 > 0 and slope50 > 0:
        return "bullish"
    if ema20.iloc[-1] < ema50.iloc[-1] and slope20 < 0 and slope50 < 0:
        return "bearish"
    return "sideways"


def calculate_indicators(df: pd.DataFrame, settings: Settings) -> IndicatorResult:
    """Compute TA fields and return enriched dataframe + compact snapshot."""
    _validate_input(df)

    out = df.copy().reset_index(drop=True)

    out["ema20"] = _ema(out["close"], settings.ema20_window)
    out["ema50"] = _ema(out["close"], settings.ema50_window)
    out["rsi14"] = _rsi(out["close"], settings.rsi14_window)

    macd_line, macd_signal, macd_hist = _macd(
        out["close"], settings.macd_fast, settings.macd_slow, settings.macd_signal
    )
    out["macd_line"] = macd_line
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_hist

    out["atr14"] = _atr(out, window=14)

    out["volume_sma20"] = out["volume"].rolling(window=20, min_periods=20).mean()
    out["relative_volume"] = out["volume"] / out["volume_sma20"]

    support, resistance = _support_resistance(out, lookback=20)
    out["support_20"] = support
    out["resistance_20"] = resistance

    trend = _classify_trend(out)
    out["trend"] = trend

    latest = out.iloc[-1]
    snapshot = {
        "symbol": latest.get("symbol", "UNKNOWN"),
        "timeframe": latest.get("timeframe", "UNKNOWN"),
        "trend": trend,
        "close": float(latest["close"]),
        "ema20": float(latest["ema20"]),
        "ema50": float(latest["ema50"]),
        "rsi14": float(latest["rsi14"]),
        "macd": {
            "line": float(latest["macd_line"]),
            "signal": float(latest["macd_signal"]),
            "hist": float(latest["macd_hist"]),
        },
        "atr14": float(latest["atr14"]) if pd.notna(latest["atr14"]) else None,
        "volume": {
            "current": float(latest["volume"]),
            "avg20": float(latest["volume_sma20"]) if pd.notna(latest["volume_sma20"]) else None,
            "relative": (
                float(latest["relative_volume"]) if pd.notna(latest["relative_volume"]) else None
            ),
        },
        "support": support,
        "resistance": resistance,
    }

    return IndicatorResult(dataframe=out, snapshot=snapshot)
