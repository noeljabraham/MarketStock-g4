"""Gemma advisor agent: structured LLM inference via local Ollama."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import requests
from pydantic import BaseModel, Field, ValidationError, field_validator

from core.config import Settings
from core.logger import EVENT_AI_RESPONSE, EVENT_ERROR, get_logger, log_event


PROMPT_FILE = Path("prompts/advisor_prompt.txt")


class GemmaAgentError(RuntimeError):
    """Raised when Gemma inference or parsing fails."""


class GemmaOutput(BaseModel):
    action: str
    confidence: int = Field(ge=0, le=100)
    entry: float
    stop_loss: float
    take_profit: float
    reason: str = Field(min_length=3)

    @field_validator("action")
    @classmethod
    def validate_action(cls, value: str) -> str:
        v = value.strip().upper()
        if v not in {"BUY", "SELL", "HOLD"}:
            raise ValueError("action must be BUY, SELL, or HOLD")
        return v


@dataclass(frozen=True)
class GemmaAdviceResult:
    input_payload: dict[str, Any]
    output: dict[str, Any]
    raw_response: str


def _load_prompt_template() -> str:
    if not PROMPT_FILE.exists():
        raise GemmaAgentError(f"Prompt template not found: {PROMPT_FILE}")
    return PROMPT_FILE.read_text(encoding="utf-8")


def _build_input_payload(
    *,
    symbol: str,
    timeframe: str,
    technical_context: dict[str, Any],
) -> dict[str, Any]:
    return {
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "trend": technical_context.get("trend"),
        "indicator_values": technical_context.get("indicator_values", {}),
        "support_resistance": technical_context.get("support_resistance", {}),
        "volume_status": technical_context.get("volume_status", {}),
        "pattern_summary": technical_context.get("pattern_summary", []),
    }


def _render_prompt(template: str, payload: dict[str, Any]) -> str:
    return template.replace("{{TECHNICAL_CONTEXT_JSON}}", json.dumps(payload, separators=(",", ":")))


def _truncate(text: str, limit: int = 1200) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "...<truncated>"


def _extract_json_blob(text: str) -> str:
    # First try fenced json blocks
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1)

    # Then first object-like braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]

    raise GemmaAgentError("No JSON object found in model output.")


def _parse_and_validate(raw_text: str) -> dict[str, Any]:
    blob = _extract_json_blob(raw_text)
    parsed = json.loads(blob)
    valid = GemmaOutput.model_validate(parsed)
    return valid.model_dump()


def _call_ollama_generate(settings: Settings, prompt: str) -> str:
    url = f"{settings.ollama_base_url.rstrip('/')}/api/generate"

    payload = {
        "model": settings.ollama_model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "top_p": 0.1,
            "num_predict": 220,
            "seed": 42,
        },
    }

    try:
        response = requests.post(url, json=payload, timeout=90)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        raise GemmaAgentError(f"Ollama request failed: {exc}") from exc

    text = data.get("response", "")
    if not text:
        raise GemmaAgentError("Ollama returned empty response field.")
    return text


def _call_llm_generate(settings: Settings, prompt: str) -> str:
    return _call_ollama_generate(settings, prompt)


def _correction_pass(settings: Settings, raw_text: str) -> str:
    repair_prompt = (
        "Convert the following text into strict JSON with keys: "
        "action, confidence, entry, stop_loss, take_profit, reason. "
        "Return JSON only.\n\nTEXT:\n"
        + raw_text
    )
    return _call_llm_generate(settings, repair_prompt)


def get_gemma_advice(
    settings: Settings,
    *,
    symbol: str,
    timeframe: str,
    technical_context: dict[str, Any],
) -> GemmaAdviceResult:
    """Run Gemma inference and return validated structured trading advice."""
    logger = get_logger(settings)

    template = _load_prompt_template()
    input_payload = _build_input_payload(
        symbol=symbol,
        timeframe=timeframe,
        technical_context=technical_context,
    )
    prompt = _render_prompt(template, input_payload)

    raw_response = ""

    try:
        raw_response = _call_llm_generate(settings, prompt)

        try:
            output = _parse_and_validate(raw_response)
        except (GemmaAgentError, json.JSONDecodeError, ValidationError):
            corrected = _correction_pass(settings, raw_response)
            output = _parse_and_validate(corrected)
            raw_response = corrected

        log_event(
            settings,
            logger,
            event=EVENT_AI_RESPONSE,
            message="Gemma advice generated",
            payload={
                "symbol": symbol.upper(),
                "timeframe": timeframe,
                "prompt_preview": _truncate(prompt),
                "response_preview": _truncate(raw_response),
                "action": output["action"],
                "confidence": output["confidence"],
            },
        )

        return GemmaAdviceResult(
            input_payload=input_payload,
            output=output,
            raw_response=raw_response,
        )

    except Exception as exc:
        log_event(
            settings,
            logger,
            event=EVENT_ERROR,
            message="Gemma advice generation failed",
            payload={
                "symbol": symbol.upper(),
                "timeframe": timeframe,
                "prompt_preview": _truncate(prompt),
                "response_preview": _truncate(raw_response),
                "error": str(exc),
            },
            severity="ERROR",
        )
        if isinstance(exc, GemmaAgentError):
            raise
        raise GemmaAgentError(str(exc)) from exc
