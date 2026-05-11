"""Technical analysis agent: orchestrates indicators and chart patterns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from core.chart_patterns import PatternError, detect_chart_patterns
from core.config import Settings
from core.indicators import IndicatorError, calculate_indicators
from core.logger import EVENT_ERROR, EVENT_INDICATORS_CALCULATED, get_logger, log_event


class TechnicalAgentError(RuntimeError):
    """Raised when technical context generation fails."""


@dataclass(frozen=True)
class TechnicalAnalysisResult:
    enriched_dataframe: pd.DataFrame
    context: dict[str, Any]


def _ensure_min_history(df: pd.DataFrame, min_rows: int = 60) -> None:
    if len(df) < min_rows:
        raise TechnicalAgentError(
            f"Insufficient candle history. Need at least {min_rows}, got {len(df)}."
        )


def _ensure_no_critical_nans(df: pd.DataFrame) -> None:
    latest = df.iloc[-1]
    critical = ["close", "ema20", "ema50", "rsi14", "macd_line", "macd_signal", "macd_hist"]
    missing = [c for c in critical if pd.isna(latest.get(c))]
    if missing:
        raise TechnicalAgentError(f"Critical indicator values are NaN on latest candle: {missing}")


def _volume_status(relative_volume: float | None) -> str:
    if relative_volume is None:
        return "unknown"
    if relative_volume >= 1.2:
        return "above_average"
    if relative_volume <= 0.8:
        return "below_average"
    return "average"


def build_technical_context(settings: Settings, candles_df: pd.DataFrame) -> TechnicalAnalysisResult:
    """Generate unified technical context from normalized candles."""
    logger = get_logger(settings)

    try:
        _ensure_min_history(candles_df)

        indicator_result = calculate_indicators(candles_df, settings)
        enriched = indicator_result.dataframe
        _ensure_no_critical_nans(enriched)

        patterns = detect_chart_patterns(enriched)
        snapshot = indicator_result.snapshot

        rel_vol = snapshot["volume"]["relative"]
        vol_status = _volume_status(rel_vol)

        context = {
            "trend": snapshot["trend"],
            "indicator_values": {
                "close": snapshot["close"],
                "ema20": snapshot["ema20"],
                "ema50": snapshot["ema50"],
                "rsi14": snapshot["rsi14"],
                "macd": snapshot["macd"],
                "atr14": snapshot["atr14"],
            },
            "support_resistance": {
                "support": snapshot["support"],
                "resistance": snapshot["resistance"],
            },
            "pattern_summary": patterns,
            "volume_status": {
                "state": vol_status,
                "current": snapshot["volume"]["current"],
                "avg20": snapshot["volume"]["avg20"],
                "relative": rel_vol,
            },
            "indicator_snapshot": snapshot,
        }

        log_event(
            settings,
            logger,
            event=EVENT_INDICATORS_CALCULATED,
            message="Technical context generated",
            payload={
                "symbol": snapshot.get("symbol"),
                "timeframe": snapshot.get("timeframe"),
                "trend": snapshot.get("trend"),
                "pattern_count": len(patterns),
                "volume_state": vol_status,
            },
        )

        return TechnicalAnalysisResult(enriched_dataframe=enriched, context=context)

    except (IndicatorError, PatternError, TechnicalAgentError) as exc:
        log_event(
            settings,
            logger,
            event=EVENT_ERROR,
            message="Technical context generation failed",
            payload={"error": str(exc)},
            severity="ERROR",
        )
        raise TechnicalAgentError(str(exc)) from exc
