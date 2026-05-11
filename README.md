# MarketStock-g4
# local-model for stock advice

## Local Setup
1. Create venv: `python -m venv .venv`
2. Activate venv (PowerShell): `.\.venv\Scripts\Activate.ps1`
3. If pip missing, repair: `python -m ensurepip --upgrade`
4. Install deps: `pip install -r requirements.txt`
5. Copy env: `.env.example` -> `.env` (already scaffolded)

## Ollama
1. Install and start Ollama service.
2. Pull model: `ollama pull gemma4:e4b`
3. Verify: `ollama list`

## Run
- API (planned): `uvicorn api.routes:app --reload --host 127.0.0.1 --port 8000`
- UI (planned): `streamlit run ui/dashboard.py --server.address 127.0.0.1 --server.port 8501`
- Bootstrap check: `python app.py`

## Scaffolded Structure
- `agents/`, `core/`, `database/`, `api/`, `prompts/`, `ui/`, `logs/`
- Starter files are in place per design doc structure.
