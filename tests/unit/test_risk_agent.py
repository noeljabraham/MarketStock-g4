from __future__ import annotations

from agents.risk_agent import validate_risk_plan
from core.config import load_settings


def test_risk_validation_directional_fix_and_downgrade():
    settings = load_settings()
    technical_context = {"indicator_values": {"close": 100.0, "atr14": 2.0}}

    result = validate_risk_plan(
        settings,
        llm_output={
            "action": "SELL",
            "confidence": 80,
            "entry": 100.0,
            "stop_loss": 95.0,
            "take_profit": 102.0,
            "reason": "test",
        },
        technical_context=technical_context,
    )

    assert result.trade_plan["action"] == "SELL"
    assert result.trade_plan["stop_loss"] > result.trade_plan["entry"]
    assert result.trade_plan["take_profit"] < result.trade_plan["entry"]
    assert result.verdict in {"DOWNGRADED", "APPROVED"}


def test_risk_validation_missing_fields_fallback():
    settings = load_settings()
    technical_context = {"indicator_values": {"close": 110.0, "atr14": 1.5}}

    result = validate_risk_plan(
        settings,
        llm_output={"action": "BUY", "confidence": 60, "entry": 110.0, "reason": "x"},
        technical_context=technical_context,
    )

    assert result.trade_plan["stop_loss"] is not None
    assert result.trade_plan["take_profit"] is not None
    assert any("fallback" in n.lower() for n in result.notes)
