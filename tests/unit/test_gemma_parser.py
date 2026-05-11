from __future__ import annotations

import json

from agents import gemma_agent
from core.config import load_settings


def test_parse_and_validate_accepts_wrapped_json():
    raw = "```json\n{\"action\":\"hold\",\"confidence\":40,\"entry\":100,\"stop_loss\":98,\"take_profit\":104,\"reason\":\"unclear\"}\n```"
    out = gemma_agent._parse_and_validate(raw)
    assert out["action"] == "HOLD"
    assert out["confidence"] == 40


def test_correction_pass_used_for_malformed_json(monkeypatch):
    settings = load_settings()

    calls = {"n": 0}

    def fake_call(_settings, prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "not-json"
        return json.dumps(
            {
                "action": "BUY",
                "confidence": 70,
                "entry": 100.0,
                "stop_loss": 98.0,
                "take_profit": 104.0,
                "reason": "fixed",
            }
        )

    monkeypatch.setattr(gemma_agent, "_call_llm_generate", fake_call)

    result = gemma_agent.get_gemma_advice(
        settings,
        symbol="AAPL",
        timeframe="1h",
        technical_context={
            "trend": "bullish",
            "indicator_values": {"close": 100},
            "support_resistance": {},
            "volume_status": {},
            "pattern_summary": [],
        },
    )

    assert result.output["action"] == "BUY"
    assert calls["n"] == 2
