"""Recommendation agent: aggregate agent outputs into final payload."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from core.config import Settings
from core.logger import EVENT_ERROR, EVENT_RECOMMENDATION_EMITTED, get_logger, log_event
from database.db import insert_recommendation


class RecommendationAgentError(RuntimeError):
    """Raised when recommendation aggregation fails."""


@dataclass(frozen=True)
class RecommendationResult:
    recommendation_id: int
    payload: dict[str, Any]


def _top_reasons(
    *,
    llm_reason: str,
    trend: str,
    rsi14: float | None,
    pattern_summary: list[dict[str, Any]],
    risk_notes: list[str],
) -> list[str]:
    reasons: list[str] = []

    if llm_reason:
        reasons.append(llm_reason)

    reasons.append(f"Trend classified as {trend}.")

    if rsi14 is not None:
        reasons.append(f"RSI14 at {rsi14:.2f}.")

    if pattern_summary:
        top = pattern_summary[0]
        reasons.append(
            f"Top pattern: {top.get('name')} ({top.get('direction')}) confidence {top.get('confidence')}"
        )

    reasons.extend(risk_notes[:2])
    return reasons[:5]


def _resolve_action_conflict(risk_plan: dict[str, Any], risk_verdict: str) -> tuple[str, int, list[str]]:
    notes: list[str] = []
    action = str(risk_plan.get("action", "HOLD")).upper()
    confidence = int(risk_plan.get("confidence", 0))

    if risk_verdict == "REJECTED":
        action = "HOLD"
        confidence = min(confidence, 25)
        notes.append("Risk verdict rejected setup. Forced HOLD.")
    elif risk_verdict == "DOWNGRADED":
        confidence = min(confidence, 45)
        notes.append("Risk verdict downgraded setup confidence.")

    return action, confidence, notes


def build_final_recommendation(
    settings: Settings,
    *,
    symbol: str,
    timeframe: str,
    technical_context: dict[str, Any],
    gemma_output: dict[str, Any],
    risk_result: dict[str, Any],
) -> RecommendationResult:
    """Aggregate technical + LLM + risk outputs and persist final recommendation."""
    logger = get_logger(settings)

    try:
        risk_plan = risk_result.get("trade_plan", {})
        risk_metrics = risk_result.get("risk_metrics", {})
        risk_verdict = str(risk_result.get("verdict", "APPROVED"))
        risk_notes = list(risk_result.get("notes", []))

        action, confidence, conflict_notes = _resolve_action_conflict(risk_plan, risk_verdict)

        entry = float(risk_plan.get("entry", technical_context["indicator_values"]["close"]))
        stop_loss = float(risk_plan.get("stop_loss", entry))
        take_profit = float(risk_plan.get("take_profit", entry))
        reason = str(risk_plan.get("reason", gemma_output.get("reason", "No reason")))

        indicators = technical_context.get("indicator_values", {})
        pattern_summary = technical_context.get("pattern_summary", [])

        explain_top_reasons = _top_reasons(
            llm_reason=reason,
            trend=str(technical_context.get("trend", "unknown")),
            rsi14=indicators.get("rsi14"),
            pattern_summary=pattern_summary,
            risk_notes=risk_notes + conflict_notes,
        )

        key_indicator_evidence = {
            "trend": technical_context.get("trend"),
            "ema20": indicators.get("ema20"),
            "ema50": indicators.get("ema50"),
            "rsi14": indicators.get("rsi14"),
            "macd": indicators.get("macd"),
            "support": technical_context.get("support_resistance", {}).get("support"),
            "resistance": technical_context.get("support_resistance", {}).get("resistance"),
            "volume_state": technical_context.get("volume_status", {}).get("state"),
        }

        final_payload = {
            "symbol": symbol.upper(),
            "timeframe": timeframe,
            "action": action,
            "confidence": confidence,
            "entry": round(entry, 4),
            "stop_loss": round(stop_loss, 4),
            "take_profit": round(take_profit, 4),
            "reasoning": reason,
            "risk_verdict": risk_verdict,
            "risk_metrics": risk_metrics,
            "explainability": {
                "top_reasons": explain_top_reasons,
                "key_indicator_evidence": key_indicator_evidence,
                "risk_notes": risk_notes + conflict_notes,
            },
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        recommendation_id = insert_recommendation(
            settings,
            symbol=final_payload["symbol"],
            timeframe=final_payload["timeframe"],
            action=final_payload["action"],
            confidence=float(final_payload["confidence"]),
            entry=final_payload["entry"],
            stop_loss=final_payload["stop_loss"],
            take_profit=final_payload["take_profit"],
            reasoning=final_payload["reasoning"],
            indicator_snapshot=technical_context.get("indicator_snapshot", {}),
            created_at=final_payload["created_at"],
        )

        final_payload["recommendation_id"] = recommendation_id

        log_event(
            settings,
            logger,
            event=EVENT_RECOMMENDATION_EMITTED,
            message="Final recommendation emitted",
            payload={
                "recommendation_id": recommendation_id,
                "symbol": final_payload["symbol"],
                "timeframe": final_payload["timeframe"],
                "action": final_payload["action"],
                "confidence": final_payload["confidence"],
                "risk_verdict": risk_verdict,
            },
        )

        return RecommendationResult(recommendation_id=recommendation_id, payload=final_payload)

    except Exception as exc:
        log_event(
            settings,
            logger,
            event=EVENT_ERROR,
            message="Recommendation aggregation failed",
            payload={"symbol": symbol.upper(), "timeframe": timeframe, "error": str(exc)},
            severity="ERROR",
        )
        if isinstance(exc, RecommendationAgentError):
            raise
        raise RecommendationAgentError(str(exc)) from exc
