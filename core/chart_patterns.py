"""Chart pattern recognition with heuristic + optional TA-Lib backend."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import pandas as pd


REQUIRED_COLUMNS = ("open", "high", "low", "close")


@dataclass(frozen=True)
class PatternSignal:
    name: str
    direction: str
    confidence: float
    candle_index: int
    timestamp: str | None
    source: str


class PatternError(RuntimeError):
    """Raised when chart pattern detection cannot run."""


def _use_talib() -> bool:
    return os.getenv("ENABLE_TALIB_PATTERNS", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _validate_df(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise PatternError(f"Missing required OHLC columns for pattern detection: {missing}")
    if len(df) < 3:
        raise PatternError("Need at least 3 candles for pattern detection.")


def _body_size(c: pd.Series) -> float:
    return abs(float(c["close"]) - float(c["open"]))


def _range_size(c: pd.Series) -> float:
    return max(float(c["high"]) - float(c["low"]), 1e-9)


def _upper_wick(c: pd.Series) -> float:
    return float(c["high"]) - max(float(c["open"]), float(c["close"]))


def _lower_wick(c: pd.Series) -> float:
    return min(float(c["open"]), float(c["close"])) - float(c["low"])


def _is_bullish(c: pd.Series) -> bool:
    return float(c["close"]) > float(c["open"])


def _is_bearish(c: pd.Series) -> bool:
    return float(c["close"]) < float(c["open"])


def _detect_bullish_engulfing(prev_c: pd.Series, cur_c: pd.Series) -> float | None:
    if not (_is_bearish(prev_c) and _is_bullish(cur_c)):
        return None

    prev_open = float(prev_c["open"])
    prev_close = float(prev_c["close"])
    cur_open = float(cur_c["open"])
    cur_close = float(cur_c["close"])

    engulfs = cur_open <= prev_close and cur_close >= prev_open
    if not engulfs:
        return None

    ratio = _body_size(cur_c) / max(_body_size(prev_c), 1e-9)
    return float(min(0.95, 0.6 + 0.1 * ratio))


def _detect_bearish_engulfing(prev_c: pd.Series, cur_c: pd.Series) -> float | None:
    if not (_is_bullish(prev_c) and _is_bearish(cur_c)):
        return None

    prev_open = float(prev_c["open"])
    prev_close = float(prev_c["close"])
    cur_open = float(cur_c["open"])
    cur_close = float(cur_c["close"])

    engulfs = cur_open >= prev_close and cur_close <= prev_open
    if not engulfs:
        return None

    ratio = _body_size(cur_c) / max(_body_size(prev_c), 1e-9)
    return float(min(0.95, 0.6 + 0.1 * ratio))


def _detect_doji(cur_c: pd.Series) -> float | None:
    body = _body_size(cur_c)
    total = _range_size(cur_c)
    if body / total <= 0.1:
        score = 0.55 + (0.1 - (body / total)) * 2.0
        return float(min(0.9, max(0.55, score)))
    return None


def _detect_hammer(cur_c: pd.Series) -> float | None:
    body = _body_size(cur_c)
    total = _range_size(cur_c)
    lw = _lower_wick(cur_c)
    uw = _upper_wick(cur_c)

    if lw >= 2 * body and uw <= body and body / total <= 0.35:
        ratio = lw / max(body, 1e-9)
        return float(min(0.92, 0.6 + 0.05 * ratio))
    return None


def _detect_shooting_star(cur_c: pd.Series) -> float | None:
    body = _body_size(cur_c)
    total = _range_size(cur_c)
    lw = _lower_wick(cur_c)
    uw = _upper_wick(cur_c)

    if uw >= 2 * body and lw <= body and body / total <= 0.35:
        ratio = uw / max(body, 1e-9)
        return float(min(0.92, 0.6 + 0.05 * ratio))
    return None


def _ts(df: pd.DataFrame, idx: int) -> str | None:
    if "timestamp" not in df.columns:
        return None
    val = df.iloc[idx]["timestamp"]
    return str(val) if val is not None else None


def _detect_with_heuristics(df: pd.DataFrame) -> list[PatternSignal]:
    signals: list[PatternSignal] = []

    for i in range(1, len(df)):
        prev_c = df.iloc[i - 1]
        cur_c = df.iloc[i]

        bull_engulf = _detect_bullish_engulfing(prev_c, cur_c)
        if bull_engulf is not None:
            signals.append(
                PatternSignal(
                    name="bullish_engulfing",
                    direction="bullish",
                    confidence=round(bull_engulf, 3),
                    candle_index=i,
                    timestamp=_ts(df, i),
                    source="heuristic",
                )
            )

        bear_engulf = _detect_bearish_engulfing(prev_c, cur_c)
        if bear_engulf is not None:
            signals.append(
                PatternSignal(
                    name="bearish_engulfing",
                    direction="bearish",
                    confidence=round(bear_engulf, 3),
                    candle_index=i,
                    timestamp=_ts(df, i),
                    source="heuristic",
                )
            )

        doji = _detect_doji(cur_c)
        if doji is not None:
            signals.append(
                PatternSignal(
                    name="doji",
                    direction="neutral",
                    confidence=round(doji, 3),
                    candle_index=i,
                    timestamp=_ts(df, i),
                    source="heuristic",
                )
            )

        hammer = _detect_hammer(cur_c)
        if hammer is not None:
            signals.append(
                PatternSignal(
                    name="hammer",
                    direction="bullish",
                    confidence=round(hammer, 3),
                    candle_index=i,
                    timestamp=_ts(df, i),
                    source="heuristic",
                )
            )

        star = _detect_shooting_star(cur_c)
        if star is not None:
            signals.append(
                PatternSignal(
                    name="shooting_star",
                    direction="bearish",
                    confidence=round(star, 3),
                    candle_index=i,
                    timestamp=_ts(df, i),
                    source="heuristic",
                )
            )

    return signals


def _detect_with_talib(df: pd.DataFrame) -> list[PatternSignal]:
    try:
        import talib  # type: ignore
    except ImportError:
        return []

    open_ = df["open"].astype(float).values
    high = df["high"].astype(float).values
    low = df["low"].astype(float).values
    close = df["close"].astype(float).values

    mapping = {
        "bullish_engulfing": (talib.CDLENGULFING(open_, high, low, close), "bullish"),
        "bearish_engulfing": (talib.CDLENGULFING(open_, high, low, close), "bearish"),
        "doji": (talib.CDLDOJI(open_, high, low, close), "neutral"),
        "hammer": (talib.CDLHAMMER(open_, high, low, close), "bullish"),
        "shooting_star": (talib.CDLSHOOTINGSTAR(open_, high, low, close), "bearish"),
    }

    signals: list[PatternSignal] = []

    for i in range(len(df)):
        engulf_val = mapping["bullish_engulfing"][0][i]
        if engulf_val > 0:
            signals.append(
                PatternSignal(
                    name="bullish_engulfing",
                    direction="bullish",
                    confidence=0.9,
                    candle_index=i,
                    timestamp=_ts(df, i),
                    source="talib",
                )
            )
        if engulf_val < 0:
            signals.append(
                PatternSignal(
                    name="bearish_engulfing",
                    direction="bearish",
                    confidence=0.9,
                    candle_index=i,
                    timestamp=_ts(df, i),
                    source="talib",
                )
            )

        if mapping["doji"][0][i] != 0:
            signals.append(
                PatternSignal(
                    name="doji",
                    direction="neutral",
                    confidence=0.8,
                    candle_index=i,
                    timestamp=_ts(df, i),
                    source="talib",
                )
            )

        if mapping["hammer"][0][i] > 0:
            signals.append(
                PatternSignal(
                    name="hammer",
                    direction="bullish",
                    confidence=0.85,
                    candle_index=i,
                    timestamp=_ts(df, i),
                    source="talib",
                )
            )

        if mapping["shooting_star"][0][i] < 0:
            signals.append(
                PatternSignal(
                    name="shooting_star",
                    direction="bearish",
                    confidence=0.85,
                    candle_index=i,
                    timestamp=_ts(df, i),
                    source="talib",
                )
            )

    return signals


def detect_chart_patterns(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Detect chart patterns and return list with confidence heuristics."""
    _validate_df(df)

    signals = _detect_with_heuristics(df)

    if _use_talib():
        talib_signals = _detect_with_talib(df)
        if talib_signals:
            signals = talib_signals

    signals = sorted(signals, key=lambda s: (s.candle_index, s.confidence), reverse=True)

    return [
        {
            "name": s.name,
            "direction": s.direction,
            "confidence": s.confidence,
            "candle_index": s.candle_index,
            "timestamp": s.timestamp,
            "source": s.source,
        }
        for s in signals
    ]
