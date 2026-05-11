"""Real-time screener and scoring engine for stock suggestions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agents.data_agent import DataAgentError, fetch_market_data
from agents.technical_agent import TechnicalAgentError, build_technical_context
from core.config import Settings
from core.logger import EVENT_ERROR, EVENT_RECOMMENDATION_EMITTED, get_logger, log_event


class ScreenerAgentError(RuntimeError):
    """Raised when screener pipeline fails completely."""


@dataclass(frozen=True)
class ScoredSuggestion:
    symbol: str
    timeframe: str
    action: str
    score: float
    confidence: int
    trend: str
    entry: float
    stop_loss: float
    take_profit: float
    risk_reward_estimate: float
    volume_relative: float | None
    reasoning: list[str]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _score_from_context(symbol: str, timeframe: str, context: dict[str, Any]) -> ScoredSuggestion:
    indicator_values = context.get("indicator_values", {})
    support_resistance = context.get("support_resistance", {})
    volume_status = context.get("volume_status", {})

    close = float(indicator_values.get("close", 0.0))
    ema20 = float(indicator_values.get("ema20", 0.0))
    ema50 = float(indicator_values.get("ema50", 0.0))
    rsi14 = float(indicator_values.get("rsi14", 50.0))
    macd = indicator_values.get("macd", {}) or {}
    macd_hist = float(macd.get("hist", 0.0))
    atr14 = indicator_values.get("atr14")
    atr14 = float(atr14) if atr14 is not None else None

    support = float(support_resistance.get("support", close))
    resistance = float(support_resistance.get("resistance", close))
    rel_vol = volume_status.get("relative")
    rel_vol = float(rel_vol) if rel_vol is not None else None
    trend = str(context.get("trend", "sideways")).lower()

    score = 0.0
    reasons: list[str] = []

    if close > ema20:
        score += 20
        reasons.append("Price above EMA20")
    if ema20 > ema50:
        score += 20
        reasons.append("EMA20 above EMA50")
    if trend == "bullish":
        score += 15
        reasons.append("Trend bullish")
    elif trend == "bearish":
        score -= 15
        reasons.append("Trend bearish")

    if macd_hist > 0:
        score += 12
        reasons.append("MACD histogram positive")
    else:
        score -= 8
        reasons.append("MACD histogram negative")

    if 50 <= rsi14 <= 70:
        score += 12
        reasons.append("RSI in momentum zone")
    elif rsi14 > 75:
        score -= 10
        reasons.append("RSI overbought risk")
    elif rsi14 < 35:
        score -= 6
        reasons.append("RSI weak")

    if rel_vol is not None:
        if rel_vol >= 1.5:
            score += 12
            reasons.append("Strong relative volume")
        elif rel_vol >= 1.1:
            score += 7
            reasons.append("Above-average relative volume")
        elif rel_vol < 0.8:
            score -= 6
            reasons.append("Low relative volume")

    upside = max(resistance - close, 0.0)
    downside = max(close - support, 0.0001)
    rr_estimate = upside / downside if downside > 0 else 0.0
    if rr_estimate >= 2.0:
        score += 9
        reasons.append("Risk/reward estimate strong")
    elif rr_estimate >= 1.4:
        score += 5
        reasons.append("Risk/reward estimate acceptable")
    else:
        score -= 5
        reasons.append("Risk/reward estimate weak")

    if atr14 is not None and close > 0:
        atr_pct = atr14 / close
        if atr_pct > 0.05:
            score -= 8
            reasons.append("Volatility elevated")

    score = _clamp(score, 0.0, 100.0)

    if score >= 70:
        action = "BUY"
    elif score < 35 and trend == "bearish":
        action = "SELL"
    else:
        action = "HOLD"

    confidence = int(round(score))
    stop_loss = support if support < close else close * 0.98
    take_profit = resistance if resistance > close else close * 1.02

    return ScoredSuggestion(
        symbol=symbol,
        timeframe=timeframe,
        action=action,
        score=round(score, 2),
        confidence=confidence,
        trend=trend,
        entry=round(close, 4),
        stop_loss=round(float(stop_loss), 4),
        take_profit=round(float(take_profit), 4),
        risk_reward_estimate=round(float(rr_estimate), 4),
        volume_relative=round(rel_vol, 4) if rel_vol is not None else None,
        reasoning=reasons[:6],
    )


def generate_realtime_suggestions(
    settings: Settings,
    *,
    symbols: list[str],
    timeframe: str,
    top_k: int = 5,
    include_hold: bool = False,
) -> list[dict[str, Any]]:
    logger = get_logger(settings)
    if not symbols:
        raise ScreenerAgentError("No symbols provided for screener.")

    suggestions: list[ScoredSuggestion] = []
    errors: list[str] = []

    for raw in symbols:
        symbol = raw.strip().upper()
        if not symbol:
            continue
        try:
            data_result = fetch_market_data(settings, symbol=symbol, timeframe=timeframe, retries=2)
            tech_result = build_technical_context(settings, data_result.dataframe)
            suggestions.append(_score_from_context(symbol, timeframe, tech_result.context))
        except (DataAgentError, TechnicalAgentError) as exc:
            errors.append(f"{symbol}: {exc}")
            log_event(
                settings,
                logger,
                event=EVENT_ERROR,
                message="Screener symbol skipped due to analysis error",
                payload={"symbol": symbol, "timeframe": timeframe, "error": str(exc)},
                severity="ERROR",
            )

    if not suggestions:
        raise ScreenerAgentError(f"Screener failed for all symbols. Errors: {errors[:5]}")

    ranked = sorted(
        suggestions,
        key=lambda x: (x.score, x.confidence, x.action == "BUY"),
        reverse=True,
    )
    if not include_hold:
        ranked = [row for row in ranked if row.action == "BUY"] or ranked
    ranked = ranked[:top_k]

    payload = [
        {
            "symbol": item.symbol,
            "timeframe": item.timeframe,
            "action": item.action,
            "score": item.score,
            "confidence": item.confidence,
            "trend": item.trend,
            "entry": item.entry,
            "stop_loss": item.stop_loss,
            "take_profit": item.take_profit,
            "risk_reward_estimate": item.risk_reward_estimate,
            "volume_relative": item.volume_relative,
            "reasoning": item.reasoning,
        }
        for item in ranked
    ]

    log_event(
        settings,
        logger,
        event=EVENT_RECOMMENDATION_EMITTED,
        message="Realtime screener suggestions generated",
        payload={
            "timeframe": timeframe,
            "requested_symbols": len(symbols),
            "ranked_symbols": len(payload),
            "include_hold": include_hold,
            "top_k": top_k,
        },
    )
    return payload
