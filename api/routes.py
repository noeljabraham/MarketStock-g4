"""FastAPI backend routes and orchestration pipeline."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import time
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from agents.data_agent import DataAgentError, fetch_market_data, get_default_watchlist, suggest_symbols
from agents.gemma_agent import GemmaAgentError, get_gemma_advice
from agents.recommendation_agent import RecommendationAgentError, build_final_recommendation
from agents.risk_agent import RiskAgentError, validate_risk_plan
from agents.screener_agent import ScreenerAgentError, generate_realtime_suggestions
from agents.technical_agent import TechnicalAgentError, build_technical_context
from core.config import Settings, load_settings
from core.logger import EVENT_ERROR, EVENT_RECOMMENDATION_EMITTED, get_logger, log_event
from database.db import fetch_latest_recommendations, fetch_logs, init_db


app = FastAPI(title="AI Trading Advisor API", version="1.0.0")
settings: Settings = load_settings()
STEP_TIMEOUT_SECONDS = 120
LOCAL_CLIENTS = {"127.0.0.1", "::1", "localhost"}
DEBOUNCE_WINDOW_SECONDS = 4.0
_RECENT_ANALYZE_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


async def _run_step(
    func: Any,
    *args: Any,
    timeout_seconds: int = STEP_TIMEOUT_SECONDS,
    retries: int = 1,
    **kwargs: Any,
) -> Any:
    last_exc: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(func, *args, **kwargs),
                timeout=timeout_seconds,
            )
        except Exception as exc:
            last_exc = exc
            if attempt == retries:
                break
            await asyncio.sleep(0.6)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Step failed without explicit exception.")


class AnalyzeRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=20)
    timeframe: Literal["15m", "1h", "1d"]

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return value.strip().upper()


class AnalyzeResponse(BaseModel):
    request_id: str
    recommendation: dict[str, Any]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    timestamp_utc: str


@app.on_event("startup")
async def on_startup() -> None:
    await asyncio.to_thread(init_db, settings)


@app.middleware("http")
async def enforce_localhost_middleware(request: Request, call_next: Any) -> Any:
    if not settings.enforce_localhost_only:
        return await call_next(request)

    host = request.client.host if request.client else ""
    if host not in LOCAL_CLIENTS:
        logger = get_logger(settings)
        log_event(
            settings,
            logger,
            event=EVENT_ERROR,
            message="Blocked non-local API access",
            payload={"path": str(request.url.path), "client_host": host},
            severity="ERROR",
        )
        return JSONResponse(
            status_code=403,
            content={"error": "FORBIDDEN", "message": "Localhost-only access is enforced."},
        )

    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": "VALIDATION_ERROR",
            "message": "Request validation failed.",
            "details": exc.errors(),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger = get_logger(settings)
    log_event(
        settings,
        logger,
        event=EVENT_ERROR,
        message="Unhandled API exception",
        payload={"path": str(request.url.path), "error": str(exc)},
        severity="ERROR",
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "INTERNAL_ERROR",
            "message": "Internal server error.",
        },
    )


def _agent_exception_response(exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "error": "ANALYSIS_FAILED",
            "message": str(exc),
        },
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="ai-trading-advisor-api",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest) -> AnalyzeResponse | JSONResponse:
    logger = get_logger(settings)
    request_id = str(uuid4())
    cache_key = (req.symbol.strip().upper(), req.timeframe)
    now = time.time()

    cached = _RECENT_ANALYZE_CACHE.get(cache_key)
    if cached is not None:
        cached_at, cached_payload = cached
        if now - cached_at <= DEBOUNCE_WINDOW_SECONDS:
            payload = dict(cached_payload)
            payload["request_id"] = request_id
            log_event(
                settings,
                logger,
                event=EVENT_RECOMMENDATION_EMITTED,
                message="Analyze request debounced and served from recent cache",
                payload={
                    "request_id": request_id,
                    "symbol": req.symbol,
                    "timeframe": req.timeframe,
                    "cache_age_seconds": round(now - cached_at, 3),
                },
            )
            return AnalyzeResponse(request_id=request_id, recommendation=payload)

    try:
        latencies: dict[str, float] = {}

        t0 = time.perf_counter()
        data_result = await _run_step(
            fetch_market_data,
            settings,
            symbol=req.symbol,
            timeframe=req.timeframe,
            retries=2,
            timeout_seconds=80,
        )
        latencies["data_agent_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        t1 = time.perf_counter()
        tech_result = await _run_step(
            build_technical_context,
            settings,
            data_result.dataframe,
            timeout_seconds=60,
        )
        latencies["technical_agent_ms"] = round((time.perf_counter() - t1) * 1000, 2)

        gemma_output: dict[str, Any]
        try:
            t2 = time.perf_counter()
            gemma_result = await _run_step(
                get_gemma_advice,
                settings,
                symbol=req.symbol,
                timeframe=req.timeframe,
                technical_context=tech_result.context,
                retries=2,
                timeout_seconds=140,
            )
            latencies["gemma_agent_ms"] = round((time.perf_counter() - t2) * 1000, 2)
            gemma_output = gemma_result.output
        except GemmaAgentError as gemma_exc:
            # Graceful degradation: continue pipeline with safe HOLD fallback.
            latencies["gemma_agent_ms"] = -1.0
            fallback_entry = float(tech_result.context.get("indicator_values", {}).get("close", 0.0))
            gemma_output = {
                "action": "HOLD",
                "confidence": 25,
                "entry": fallback_entry,
                "stop_loss": fallback_entry,
                "take_profit": fallback_entry,
                "reason": f"LLM unavailable/slow fallback: {gemma_exc}",
            }
            log_event(
                settings,
                logger,
                event=EVENT_ERROR,
                message="Gemma unavailable or slow; fallback HOLD applied",
                payload={
                    "request_id": request_id,
                    "symbol": req.symbol,
                    "timeframe": req.timeframe,
                    "error": str(gemma_exc),
                },
                severity="ERROR",
            )

        t3 = time.perf_counter()
        risk_result = await _run_step(
            validate_risk_plan,
            settings,
            llm_output=gemma_output,
            technical_context=tech_result.context,
            timeout_seconds=60,
        )
        latencies["risk_agent_ms"] = round((time.perf_counter() - t3) * 1000, 2)

        t4 = time.perf_counter()
        recommendation_result = await _run_step(
            build_final_recommendation,
            settings,
            symbol=req.symbol,
            timeframe=req.timeframe,
            technical_context=tech_result.context,
            gemma_output=gemma_output,
            risk_result={
                "trade_plan": risk_result.trade_plan,
                "risk_metrics": risk_result.risk_metrics,
                "verdict": risk_result.verdict,
                "notes": risk_result.notes,
            },
            timeout_seconds=60,
        )
        latencies["recommendation_agent_ms"] = round((time.perf_counter() - t4) * 1000, 2)
        latencies["total_pipeline_ms"] = round(sum(v for v in latencies.values() if v >= 0), 2)

        payload = recommendation_result.payload.copy()
        payload["request_id"] = request_id
        payload["latency_ms"] = latencies

        _RECENT_ANALYZE_CACHE[cache_key] = (time.time(), dict(payload))

        log_event(
            settings,
            logger,
            event=EVENT_RECOMMENDATION_EMITTED,
            message="Pipeline latency metrics recorded",
            payload={
                "request_id": request_id,
                "symbol": req.symbol,
                "timeframe": req.timeframe,
                "latency_ms": latencies,
            },
        )

        return AnalyzeResponse(request_id=request_id, recommendation=payload)

    except (DataAgentError, TechnicalAgentError, GemmaAgentError, RiskAgentError, RecommendationAgentError) as exc:
        log_event(
            settings,
            logger,
            event=EVENT_ERROR,
            message="Analyze pipeline failed",
            payload={
                "request_id": request_id,
                "symbol": req.symbol,
                "timeframe": req.timeframe,
                "error": str(exc),
            },
            severity="ERROR",
        )
        return _agent_exception_response(exc)


@app.get("/recommendations")
async def get_recommendations(
    symbol: str = Query(..., min_length=1, max_length=20),
    timeframe: Literal["15m", "1h", "1d"] = Query(...),
    limit: int = Query(20, ge=1, le=500),
) -> dict[str, Any]:
    records = await asyncio.to_thread(
        fetch_latest_recommendations,
        settings,
        symbol=symbol.strip().upper(),
        timeframe=timeframe,
        limit=limit,
    )
    return {
        "symbol": symbol.strip().upper(),
        "timeframe": timeframe,
        "count": len(records),
        "items": records,
    }


@app.get("/logs")
async def get_logs(
    severity: str | None = Query(None),
    event: str | None = Query(None),
    limit: int = Query(100, ge=1, le=1000),
) -> dict[str, Any]:
    sev = severity.strip().upper() if severity else None
    evt = event.strip().upper() if event else None

    items = await asyncio.to_thread(
        fetch_logs,
        settings,
        severity=sev,
        event=evt,
        limit=limit,
    )

    return {
        "count": len(items),
        "items": items,
    }


@app.get("/market/watchlist")
async def market_watchlist() -> dict[str, Any]:
    return {
        "provider": settings.market_data_provider,
        "watchlist": get_default_watchlist(settings),
    }


@app.get("/market/symbol-suggestions")
async def market_symbol_suggestions(
    q: str = Query(..., min_length=1, max_length=40),
    limit: int = Query(6, ge=1, le=25),
) -> dict[str, Any]:
    return {
        "provider": settings.market_data_provider,
        "query": q,
        "items": suggest_symbols(settings, q, max_items=limit),
    }


@app.get("/market/suggestions", response_model=None)
async def market_realtime_suggestions(
    timeframe: Literal["15m", "1h", "1d"] = Query(...),
    symbols: str | None = Query(
        None,
        description="Comma separated symbols. If empty, MARKET_WATCHLIST is used.",
    ),
    top_k: int = Query(5, ge=1, le=50),
    include_hold: bool = Query(False),
) -> Any:
    symbols_list = (
        [x.strip().upper() for x in symbols.split(",") if x.strip()]
        if symbols
        else list(get_default_watchlist(settings))
    )
    try:
        items = await _run_step(
            generate_realtime_suggestions,
            settings,
            symbols=symbols_list,
            timeframe=timeframe,
            top_k=top_k,
            include_hold=include_hold,
            timeout_seconds=180,
        )
        return {
            "provider": settings.market_data_provider,
            "timeframe": timeframe,
            "symbol_count": len(symbols_list),
            "top_k": top_k,
            "include_hold": include_hold,
            "items": items,
        }
    except ScreenerAgentError as exc:
        return JSONResponse(
            status_code=400,
            content={"error": "SCREENER_FAILED", "message": str(exc)},
        )
