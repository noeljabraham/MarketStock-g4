"""Application entrypoint for AI Trading Advisor workflow."""

from __future__ import annotations

from core.config import load_settings, validate_startup


def main() -> None:
    settings = load_settings()
    validate_startup(settings)

    print("AI Trading Advisor ready.")
    print(f"Model: {settings.ollama_model}")
    print(f"Default symbol/timeframe: {settings.default_symbol}/{settings.default_timeframe}")
    print("")
    print("Run services in separate terminals:")
    print(
        f"1) uvicorn api.routes:app --reload --host {settings.api_host} --port {settings.api_port}"
    )
    print(
        f"2) streamlit run ui/dashboard.py --server.address {settings.streamlit_host} --server.port {settings.streamlit_port}"
    )
    print("")
    print("End-to-end flow:")
    print("UI/API request -> data agent -> technical agent -> gemma agent -> risk agent -> recommendation engine -> DB/logging -> response")
    print("")
    print("Traceability and resilience:")
    print("- Request IDs are generated in /analyze responses")
    print("- Timeouts/retries are applied around data + model calls in API pipeline")
    print("- Localhost-only mode is enabled by default")


if __name__ == "__main__":
    main()
