from __future__ import annotations

from dataclasses import dataclass

from fastapi.testclient import TestClient

from agents.gemma_agent import GemmaAgentError


@dataclass
class _DataResult:
    symbol: str
    timeframe: str
    dataframe: object


@dataclass
class _TechResult:
    enriched_dataframe: object
    context: dict


@dataclass
class _GemmaResult:
    input_payload: dict
    output: dict
    raw_response: str


@dataclass
class _RiskResult:
    trade_plan: dict
    risk_metrics: dict
    verdict: str
    notes: list


@dataclass
class _RecoResult:
    recommendation_id: int
    payload: dict


def test_analyze_happy_path(api_app, fake_tech_context, fake_recommendation_payload, monkeypatch):
    import api.routes as routes

    monkeypatch.setattr(
        routes,
        "fetch_market_data",
        lambda *_args, **_kwargs: _DataResult("AAPL", "1h", object()),
    )
    monkeypatch.setattr(routes, "build_technical_context", lambda *_args, **_kwargs: _TechResult(object(), fake_tech_context))
    monkeypatch.setattr(
        routes,
        "get_gemma_advice",
        lambda *_args, **_kwargs: _GemmaResult({}, {"action": "BUY", "confidence": 70, "entry": 100.0, "stop_loss": 98.0, "take_profit": 104.0, "reason": "ok"}, "{}"),
    )
    monkeypatch.setattr(
        routes,
        "validate_risk_plan",
        lambda *_args, **_kwargs: _RiskResult(
            trade_plan={"action": "BUY", "confidence": 70, "entry": 100, "stop_loss": 98, "take_profit": 104, "reason": "ok"},
            risk_metrics={"risk_reward": 2.0},
            verdict="APPROVED",
            notes=[],
        ),
    )
    monkeypatch.setattr(routes, "build_final_recommendation", lambda *_args, **_kwargs: _RecoResult(999, fake_recommendation_payload))

    client = TestClient(api_app)
    resp = client.post("/analyze", json={"symbol": "AAPL", "timeframe": "1h"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["recommendation"]["action"] == "BUY"
    assert "request_id" in body


def test_analyze_invalid_timeframe_422(api_app):
    client = TestClient(api_app)
    resp = client.post("/analyze", json={"symbol": "AAPL", "timeframe": "2h"})
    assert resp.status_code == 422


def test_analyze_model_unavailable_fallback(api_app, fake_tech_context, monkeypatch):
    import api.routes as routes

    monkeypatch.setattr(
        routes,
        "fetch_market_data",
        lambda *_args, **_kwargs: _DataResult("AAPL", "1h", object()),
    )
    monkeypatch.setattr(routes, "build_technical_context", lambda *_args, **_kwargs: _TechResult(object(), fake_tech_context))

    def raise_model(*_args, **_kwargs):
        raise GemmaAgentError("model unavailable")

    monkeypatch.setattr(routes, "get_gemma_advice", raise_model)

    client = TestClient(api_app)
    resp = client.post("/analyze", json={"symbol": "AAPL", "timeframe": "1h"})

    assert resp.status_code == 400
    assert resp.json()["error"] == "ANALYSIS_FAILED"


def test_market_realtime_suggestions(api_app, monkeypatch):
    import api.routes as routes

    monkeypatch.setattr(
        routes,
        "generate_realtime_suggestions",
        lambda *_args, **_kwargs: [
            {
                "symbol": "AAPL",
                "timeframe": "1h",
                "action": "BUY",
                "score": 82.3,
                "confidence": 82,
                "trend": "bullish",
                "entry": 100.0,
                "stop_loss": 98.0,
                "take_profit": 104.0,
                "risk_reward_estimate": 2.0,
                "volume_relative": 1.4,
                "reasoning": ["Price above EMA20", "Trend bullish"],
            }
        ],
    )

    client = TestClient(api_app)
    resp = client.get("/market/suggestions", params={"timeframe": "1h", "symbols": "AAPL,MSFT", "top_k": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert body["timeframe"] == "1h"
    assert body["symbol_count"] == 2
    assert body["items"][0]["action"] == "BUY"
