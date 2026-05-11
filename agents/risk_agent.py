"""Risk management agent: validate and adjust trade plans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.config import Settings
from core.logger import EVENT_ERROR, EVENT_RISK_VALIDATION, get_logger, log_event


class RiskAgentError(RuntimeError):
    """Raised when risk validation cannot proceed."""


@dataclass(frozen=True)
class RiskValidationResult:
    trade_plan: dict[str, Any]
    risk_metrics: dict[str, Any]
    verdict: str
    notes: list[str]


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fallback_levels(action: str, entry: float, atr14: float | None) -> tuple[float, float]:
    # fallback distance ~ 1 ATR, else 1% of entry
    dist = atr14 if (atr14 is not None and atr14 > 0) else max(entry * 0.01, 0.01)

    if action == "BUY":
        return entry - dist, entry + (dist * 2)
    if action == "SELL":
        return entry + dist, entry - (dist * 2)
    return entry, entry


def _direction_ok(action: str, entry: float, stop_loss: float, take_profit: float) -> bool:
    if action == "BUY":
        return stop_loss < entry < take_profit
    if action == "SELL":
        return take_profit < entry < stop_loss
    return True


def _risk_reward(action: str, entry: float, stop_loss: float, take_profit: float) -> float:
    if action == "BUY":
        risk = entry - stop_loss
        reward = take_profit - entry
    elif action == "SELL":
        risk = stop_loss - entry
        reward = entry - take_profit
    else:
        return 0.0

    if risk <= 0:
        return 0.0
    return reward / risk


def validate_risk_plan(
    settings: Settings,
    *,
    llm_output: dict[str, Any],
    technical_context: dict[str, Any],
) -> RiskValidationResult:
    """Validate SL/TP, compute RR, and downgrade/reject unsafe plans."""
    logger = get_logger(settings)

    notes: list[str] = []

    try:
        action = str(llm_output.get("action", "HOLD")).upper()
        confidence = int(llm_output.get("confidence", 0))
        reason = str(llm_output.get("reason", "No reason provided"))

        if action not in {"BUY", "SELL", "HOLD"}:
            notes.append(f"Invalid action '{action}' from LLM. Fallback to HOLD.")
            action = "HOLD"
            confidence = min(confidence, 35)

        close_price = _as_float(technical_context.get("indicator_values", {}).get("close"))
        atr14 = _as_float(technical_context.get("indicator_values", {}).get("atr14"))

        entry = _as_float(llm_output.get("entry"))
        if entry is None:
            if close_price is None:
                raise RiskAgentError("Missing both LLM entry and technical close price.")
            entry = close_price
            notes.append("LLM entry missing/invalid. Used latest close price as fallback.")

        stop_loss = _as_float(llm_output.get("stop_loss"))
        take_profit = _as_float(llm_output.get("take_profit"))

        if action in {"BUY", "SELL"} and (stop_loss is None or take_profit is None):
            f_sl, f_tp = _fallback_levels(action, entry, atr14)
            stop_loss = f_sl if stop_loss is None else stop_loss
            take_profit = f_tp if take_profit is None else take_profit
            notes.append("LLM stop_loss/take_profit missing. Applied ATR-based fallback levels.")

        if stop_loss is None or take_profit is None:
            # HOLD case fallback
            stop_loss = entry
            take_profit = entry

        if action in {"BUY", "SELL"} and not _direction_ok(action, entry, stop_loss, take_profit):
            f_sl, f_tp = _fallback_levels(action, entry, atr14)
            stop_loss, take_profit = f_sl, f_tp
            confidence = min(confidence, 40)
            notes.append("Directional SL/TP invalid vs action. Replaced with fallback and downgraded confidence.")

        rr = _risk_reward(action, entry, stop_loss, take_profit)

        verdict = "APPROVED"
        if action in {"BUY", "SELL"}:
            if rr <= 0:
                verdict = "REJECTED"
                action = "HOLD"
                confidence = min(confidence, 25)
                notes.append("Invalid risk structure (risk <= 0). Forced HOLD.")
            elif rr < settings.min_risk_reward:
                verdict = "DOWNGRADED"
                confidence = min(confidence, 45)
                notes.append(
                    f"Risk-reward below threshold ({rr:.2f} < {settings.min_risk_reward:.2f}). Confidence downgraded."
                )

        risk_pct = abs(entry - stop_loss) / entry * 100 if entry > 0 else None
        if risk_pct is not None and risk_pct > settings.max_position_risk_pct:
            verdict = "DOWNGRADED" if verdict == "APPROVED" else verdict
            confidence = min(confidence, 45)
            notes.append(
                f"Position risk {risk_pct:.2f}% exceeds max {settings.max_position_risk_pct:.2f}% placeholder."
            )

        trade_plan = {
            "action": action,
            "confidence": confidence,
            "entry": round(entry, 4),
            "stop_loss": round(stop_loss, 4),
            "take_profit": round(take_profit, 4),
            "reason": reason,
        }

        risk_metrics = {
            "risk_reward": round(rr, 4),
            "position_risk_pct": round(risk_pct, 4) if risk_pct is not None else None,
            "min_risk_reward_required": settings.min_risk_reward,
            "max_position_risk_pct": settings.max_position_risk_pct,
        }

        result = RiskValidationResult(
            trade_plan=trade_plan,
            risk_metrics=risk_metrics,
            verdict=verdict,
            notes=notes,
        )

        log_event(
            settings,
            logger,
            event=EVENT_RISK_VALIDATION,
            message="Risk validation completed",
            payload={
                "action": trade_plan["action"],
                "confidence": trade_plan["confidence"],
                "risk_reward": risk_metrics["risk_reward"],
                "verdict": verdict,
                "notes": notes,
            },
        )

        return result

    except Exception as exc:
        log_event(
            settings,
            logger,
            event=EVENT_ERROR,
            message="Risk validation failed",
            payload={"error": str(exc), "llm_output": llm_output},
            severity="ERROR",
        )
        if isinstance(exc, RiskAgentError):
            raise
        raise RiskAgentError(str(exc)) from exc
