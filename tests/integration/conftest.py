from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pytest


@pytest.fixture
def api_app(monkeypatch):
    import api.routes as routes

    safe_settings = replace(
        routes.settings,
        enforce_localhost_only=False,
        validate_model_on_startup=False,
    )
    monkeypatch.setattr(routes, "settings", safe_settings)

    def fake_init_db(_settings):
        return None

    monkeypatch.setattr(routes, "init_db", fake_init_db)
    return routes.app


@pytest.fixture
def fake_tech_context():
    return {
        "trend": "bullish",
        "indicator_values": {
            "close": 100.0,
            "ema20": 99.0,
            "ema50": 97.0,
            "rsi14": 57.0,
            "macd": {"line": 1.0, "signal": 0.8, "hist": 0.2},
            "atr14": 1.8,
        },
        "support_resistance": {"support": 96.0, "resistance": 105.0},
        "pattern_summary": [],
        "volume_status": {"state": "above_average", "current": 2000, "avg20": 1500, "relative": 1.33},
        "indicator_snapshot": {
            "symbol": "AAPL",
            "timeframe": "1h",
            "trend": "bullish",
            "close": 100.0,
            "ema20": 99.0,
            "ema50": 97.0,
            "rsi14": 57.0,
            "macd": {"line": 1.0, "signal": 0.8, "hist": 0.2},
            "atr14": 1.8,
            "volume": {"current": 2000.0, "avg20": 1500.0, "relative": 1.33},
            "support": 96.0,
            "resistance": 105.0,
        },
    }


@pytest.fixture
def fake_recommendation_payload():
    now = datetime.now(timezone.utc).isoformat()
    return {
        "recommendation_id": 999,
        "symbol": "AAPL",
        "timeframe": "1h",
        "action": "BUY",
        "confidence": 72,
        "entry": 100.2,
        "stop_loss": 98.4,
        "take_profit": 104.6,
        "reasoning": "Momentum aligned",
        "risk_verdict": "APPROVED",
        "risk_metrics": {"risk_reward": 2.4},
        "explainability": {
            "top_reasons": ["x"],
            "key_indicator_evidence": {"trend": "bullish"},
            "risk_notes": [],
        },
        "created_at": now,
    }
