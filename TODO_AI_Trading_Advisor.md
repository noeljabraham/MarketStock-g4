# AI Trading Advisor - Implementation TODO List

Source docs referenced:
- AI_Trading_Advisor_PRD.docx
- AI_Trading_Advisor_Tech_Stack.docx
- AI_Trading_Advisor_Design_Document.docx

## 0. Project Bootstrap
- [x] Create base folders: `agents/`, `core/`, `database/`, `api/`, `prompts/`, `ui/`, `logs/`
- [x] Add starter files per design doc folder structure
- [x] Create Python virtual environment
- [x] Add dependencies to `requirements.txt`:
  - `fastapi`, `uvicorn`, `streamlit`, `pandas`, `numpy`, `yfinance`, `plotly`, `pandas-ta` (or `ta`), `sqlalchemy`, `python-dotenv`, `requests`, `ollama`, `pydantic`, `apscheduler`
- [x] Add optional dependencies (feature-flagged): `TA-Lib`, `langchain`, `loguru`
- [x] Add `.env.example` and local `.env` for runtime configuration
- [x] Verify Ollama installed and model available: `gemma4:e4b`
- [x] Add `README.md` with local setup and run commands

## 1. Configuration and Environment Management
- [x] Implement `core/config.py` with typed settings
- [x] Add config keys:
  - `OLLAMA_BASE_URL`, `OLLAMA_MODEL`
  - `DEFAULT_SYMBOL`, `DEFAULT_TIMEFRAME`, supported timeframes (`15m`, `1h`, `1d`)
  - indicator windows (`EMA20`, `EMA50`, `RSI14`, `MACD`)
  - risk parameters (min risk-reward, max position risk placeholder)
  - DB path and logs path
- [x] Load config via `python-dotenv`
- [x] Add startup validation for required env vars and model availability

## 2. Database and Persistence
- [x] Create SQLite DB initializer in `database/` (`trading.db`)
- [x] Create `recommendations` table:
  - `id`, `symbol`, `timeframe`, `action`, `confidence`, `entry`, `stop_loss`, `take_profit`, `reasoning`, `indicator_snapshot`, `created_at`
- [x] Create `logs` table:
  - `id`, `event`, `severity`, `context_json`, `timestamp`
- [x] Add migration/init script that is idempotent
- [x] Add data access layer functions for insert/query:
  - insert recommendation
  - fetch latest N recommendations by symbol/timeframe
  - insert log entries
  - fetch logs with filters

## 3. Logging and Auditability
- [x] Implement `core/logger.py` using Python `logging`
- [x] Configure rotating file logs at `logs/system.log`
- [x] Add structured JSON-style log payloads for agent outputs
- [x] Mirror key events into SQLite `logs` table
- [x] Define log event taxonomy: `DATA_FETCH`, `INDICATORS_CALCULATED`, `AI_RESPONSE`, `RISK_VALIDATION`, `RECOMMENDATION_EMITTED`, `ERROR`

## 4. Data Agent (Market Data Ingestion)
- [x] Implement `agents/data_agent.py`
- [x] Add yfinance fetch for OHLCV candles by symbol/timeframe
- [x] Normalize columns and timestamps
- [x] Validate required fields (`open`, `high`, `low`, `close`, `volume`)
- [x] Handle empty/invalid responses with retry + fallback errors
- [x] Return standardized dataframe schema for downstream agents

## 5. Technical Analysis Engine
- [x] Implement `core/indicators.py`
- [x] Compute EMA20, EMA50
- [x] Compute RSI14
- [x] Compute MACD (line/signal/hist)
- [x] Compute ATR (tech stack requirement)
- [x] Compute rolling volume average and relative volume
- [x] Compute support/resistance (swing points or rolling min/max)
- [x] Add trend classifier (bullish/bearish/sideways) based on EMA structure + slope
- [x] Output a compact indicator snapshot dict for prompt + DB storage

## 6. Chart Pattern Recognition
- [x] Implement `core/chart_patterns.py`
- [x] Add candlestick pattern detection (initial subset):
  - bullish engulfing
  - bearish engulfing
  - doji
  - hammer / shooting star
- [x] Include optional TA-Lib integration behind feature flag
- [x] Return detected pattern list with confidence heuristics

## 7. Technical Analysis Agent
- [x] Implement `agents/technical_agent.py`
- [x] Orchestrate indicator + chart pattern modules
- [x] Produce unified technical context object:
  - trend
  - indicator values
  - support/resistance
  - pattern summary
  - volume status
- [x] Add sanity checks for NaN/insufficient candle history

## 8. Gemma Advisor Agent (LLM Inference)
- [x] Implement `agents/gemma_agent.py`
- [x] Create prompt template in `prompts/advisor_prompt.txt`
- [x] Build strict structured input JSON from technical context
- [x] Call Ollama local API for `gemma4:e4b`
- [x] Enforce output schema:
  - `action` (`BUY`/`SELL`/`HOLD`)
  - `confidence` (0-100)
  - `entry`, `stop_loss`, `take_profit`
  - `reason`
- [x] Add output parsing + validation + correction pass for malformed JSON
- [x] Apply low temperature/deterministic settings
- [x] Log raw prompt/response for audit (with safe truncation)

## 9. Risk Management Agent
- [x] Implement `agents/risk_agent.py`
- [x] Validate stop-loss/take-profit directional correctness vs action
- [x] Compute risk-reward ratio
- [x] Reject or downgrade unsafe setups below threshold
- [x] Add fallback defaults if LLM omits risk fields
- [x] Return risk verdict and adjusted trade plan

## 10. Recommendation Engine Agent
- [x] Implement `agents/recommendation_agent.py` (or `advisor_agent.py`)
- [x] Aggregate outputs from data, technical, gemma, and risk agents
- [x] Resolve conflicts (e.g., LLM says BUY while risk says reject)
- [x] Produce final recommendation payload for API/UI
- [x] Attach explainability fields:
  - top reasons
  - key indicator evidence
  - risk notes

## 11. FastAPI Backend
- [x] Implement `api/routes.py`
- [x] Add endpoint: `GET /health`
- [x] Add endpoint: `POST /analyze` with symbol/timeframe input
- [x] Add endpoint: `GET /recommendations` (filters: symbol/timeframe/limit)
- [x] Add endpoint: `GET /logs` (filters: severity/event/limit)
- [x] Add Pydantic request/response models
- [x] Add centralized error handling and validation errors
- [x] Add async orchestration for agent pipeline

## 12. Streamlit Dashboard
- [x] Implement `ui/dashboard.py`
- [x] Add symbol search input
- [x] Add timeframe selector (`15m`, `1h`, `1d`)
- [x] Add run analysis action
- [x] Add Plotly candlestick chart
- [x] Add indicator overlays (EMA20/EMA50, MACD, RSI panel, volume)
- [x] Add recommendation panel:
  - action badge (BUY/SELL/HOLD)
  - confidence score
  - entry/SL/TP
  - reasoning text
- [x] Add historical recommendations table
- [x] Add audit log viewer
- [x] Apply dark trading theme styling

## 13. End-to-End Orchestration
- [x] Create `app.py` entrypoint to start FastAPI + Streamlit workflow instructions
- [x] Wire full workflow:
  - UI/API request -> data agent -> technical agent -> gemma agent -> risk agent -> recommendation engine -> DB/logging -> response
- [x] Add request IDs for traceability across agents
- [x] Add timeout and retry strategy for data and model calls

## 14. Security (Local-Only V1)
- [x] Enforce localhost-only binding for FastAPI/Streamlit
- [x] Disable remote exposure by default
- [x] Keep secrets only in `.env` (never in source)
- [x] Add basic dashboard access gate (simple password) as optional toggle
- [x] Add audit log for login/access attempts (if gate enabled)

## 15. Testing and Validation
- [x] Add unit tests:
  - indicators calculations
  - risk validation logic
  - LLM output parser/schema enforcement
- [x] Add integration tests:
  - `/analyze` happy path
  - invalid symbol/timeframe
  - model unavailable fallback
- [x] Add smoke tests for dashboard rendering and API health
- [x] Add test fixtures for sample OHLCV data
- [x] Add paper-scenario test cases (bullish, bearish, choppy markets)

## 16. Performance and Reliability
- [x] Add in-memory caching for recent market data
- [x] Add throttling/debouncing for repeated symbol/timeframe requests
- [x] Measure per-agent latency and log metrics
- [x] Add graceful degradation when Ollama is slow/unavailable

## 17. Documentation
- [ ] Document architecture and data flow in `README.md`
- [ ] Add API usage examples and sample request/response JSON
- [ ] Add dashboard user guide
- [ ] Add risk disclaimer: advisory only, not financial guarantee
- [ ] Add troubleshooting section (Ollama/model/data issues)

## 18. V2+ Backlog (From PRD/Tech/Design Roadmap)
- [ ] Paper trading simulator
- [ ] Portfolio tracking
- [ ] News sentiment analysis
- [ ] Broker integrations
- [ ] Optional auto-trade execution (guard-railed)
- [ ] Multi-exchange support
- [ ] Telegram/Discord alerts
- [ ] Reinforcement learning experiments
- [ ] Cloud/distributed deployment

## Suggested Build Order (Execution Plan)
- [ ] Milestone 1: Bootstrap + config + DB + logging
- [ ] Milestone 2: Data agent + technical engine + chart patterns
- [ ] Milestone 3: Gemma agent + risk agent + recommendation engine
- [ ] Milestone 4: FastAPI endpoints + schema validation
- [ ] Milestone 5: Streamlit dashboard + charts + history/log views
- [ ] Milestone 6: testing + hardening + documentation
