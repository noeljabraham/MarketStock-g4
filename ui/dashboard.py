"""Streamlit dashboard for AI Trading Advisor."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

# Ensure project root is importable when Streamlit runs this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.data_agent import fetch_market_data, suggest_symbols
from agents.technical_agent import build_technical_context
from core.config import load_settings
from database.db import insert_log_entry


settings = load_settings()
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def _audit_access(event: str, severity: str, context: dict[str, Any]) -> None:
    if not settings.dashboard_auth_enabled:
        return
    insert_log_entry(
        settings,
        event=event,
        severity=severity,
        context=context,
        timestamp=datetime.now(timezone.utc),
    )


def _access_gate() -> bool:
    if not settings.dashboard_auth_enabled:
        return True

    if "dashboard_auth_ok" not in st.session_state:
        st.session_state["dashboard_auth_ok"] = False

    if st.session_state["dashboard_auth_ok"]:
        return True

    st.warning("Dashboard access gate enabled.")
    pwd = st.text_input("Dashboard Password", type="password")
    if st.button("Unlock Dashboard"):
        if pwd == settings.dashboard_password and pwd != "":
            st.session_state["dashboard_auth_ok"] = True
            _audit_access("DASHBOARD_ACCESS_GRANTED", "INFO", {"status": "success"})
            st.success("Access granted.")
            st.rerun()
        else:
            _audit_access("DASHBOARD_ACCESS_DENIED", "WARNING", {"status": "failed"})
            st.error("Invalid password.")
    return False


def _theme() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(1200px 600px at 20% 0%, #1f2937 0%, #0b1220 60%, #070b14 100%);
            color: #e5e7eb;
        }
        .title {
            font-size: 2rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 0.25rem;
        }
        .subtitle {
            color: #9ca3af;
            margin-bottom: 1rem;
        }
        .card {
            border: 1px solid #334155;
            border-radius: 14px;
            padding: 0.8rem 1rem;
            background: rgba(15, 23, 42, 0.7);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _api_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    r = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=180)
    r.raise_for_status()
    return r.json()


def _api_get(path: str, params: dict[str, Any]) -> dict[str, Any]:
    r = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def _build_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.5, 0.18, 0.16, 0.16],
        subplot_titles=("Price + EMA", "Volume", "MACD", "RSI14"),
    )

    fig.add_trace(
        go.Candlestick(
            x=df["timestamp"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="OHLC",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ema20"], name="EMA20", line=dict(width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["ema50"], name="EMA50", line=dict(width=1.6)), row=1, col=1)

    fig.add_trace(go.Bar(x=df["timestamp"], y=df["volume"], name="Volume"), row=2, col=1)

    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["macd_line"], name="MACD"), row=3, col=1)
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["macd_signal"], name="Signal"), row=3, col=1)
    fig.add_trace(go.Bar(x=df["timestamp"], y=df["macd_hist"], name="Hist"), row=3, col=1)

    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["rsi14"], name="RSI14"), row=4, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", row=4, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#10b981", row=4, col=1)

    fig.update_layout(
        height=930,
        template="plotly_dark",
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
    )

    return fig


def _badge(action: str) -> str:
    action = action.upper()
    if action == "BUY":
        return "BUY"
    if action == "SELL":
        return "SELL"
    return "HOLD"


def _action_rank(action: str) -> int:
    a = action.upper()
    if a == "BUY":
        return 3
    if a == "HOLD":
        return 2
    return 1


def _collect_suggestions(watchlist: list[str], timeframe: str) -> pd.DataFrame:
    symbols = [x.strip().upper() for x in watchlist if x.strip()]
    if not symbols:
        return pd.DataFrame()

    response = _api_get(
        "/market/suggestions",
        {
            "timeframe": timeframe,
            "symbols": ",".join(symbols),
            "top_k": max(len(symbols), 3),
            "include_hold": True,
        },
    )
    rows = response.get("items", [])
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["risk_verdict"] = df["action"].map({"BUY": "APPROVED", "HOLD": "CAUTION", "SELL": "REJECTED"}).fillna("UNKNOWN")
    df["reasoning"] = df["reasoning"].apply(lambda x: "; ".join(x) if isinstance(x, list) else str(x))
    df["action_score"] = df["action"].apply(_action_rank)
    df["risk_score"] = (df["risk_verdict"].astype(str).str.upper() == "APPROVED").astype(int)
    df = df.sort_values(["action_score", "confidence", "risk_score"], ascending=[False, False, False])
    return df


def main() -> None:
    st.set_page_config(page_title="AI Trading Advisor", layout="wide")
    _theme()

    if not _access_gate():
        return

    st.markdown('<div class="title">AI Trading Advisor</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Local Gemma + technical analysis + risk-managed recommendations</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.3, 1, 1])
    with c1:
        symbol_input = st.text_input("Symbol", value=settings.default_symbol).upper().strip()
    with c2:
        timeframe = st.selectbox("Timeframe", options=list(settings.supported_timeframes), index=list(settings.supported_timeframes).index(settings.default_timeframe))
    with c3:
        run = st.button("Run Analysis", use_container_width=True)
    symbol = symbol_input

    candidates = suggest_symbols(settings, symbol_input)
    if candidates:
        picked = st.selectbox(
            "Did you mean (Yahoo symbols)?",
            options=["(use typed symbol)"] + candidates,
            index=0,
            help="Pick suggested symbol from active market data provider.",
        )
        if picked != "(use typed symbol)":
            symbol = picked

    st.markdown("### Auto Suggest Stocks")
    try:
        watchlist_response = _api_get("/market/watchlist", {})
        default_watchlist = ",".join(watchlist_response.get("watchlist", []))
    except Exception:
        default_watchlist = ",".join(settings.market_watchlist)
    watchlist_raw = st.text_input(
        "Watchlist (comma separated Yahoo symbols)",
        value=default_watchlist,
        help="Example: AAPL,MSFT,NVDA,^NSEI,RELIANCE.NS",
    )
    auto_suggest = st.button("Auto Suggest Stocks", use_container_width=True)

    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None

    if run:
        if not symbol:
            st.error("Symbol is required.")
            st.stop()

        try:
            api_result = _api_post("/analyze", {"symbol": symbol, "timeframe": timeframe})
            rec = api_result["recommendation"]
            st.session_state["last_result"] = rec

            data_result = fetch_market_data(settings, symbol=symbol, timeframe=timeframe)
            tech = build_technical_context(settings, data_result.dataframe)
            enriched = tech.enriched_dataframe.tail(220)

            st.success(f"Analysis complete. Request ID: {api_result['request_id']}")

            left, right = st.columns([2.1, 1])
            with left:
                st.plotly_chart(_build_chart(enriched), use_container_width=True)

            with right:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.subheader("Recommendation")
                st.metric("Action", _badge(rec["action"]))
                st.metric("Confidence", f"{rec['confidence']}%")
                st.write(f"**Entry:** {rec['entry']}")
                st.write(f"**Stop Loss:** {rec['stop_loss']}")
                st.write(f"**Take Profit:** {rec['take_profit']}")
                st.write(f"**Reasoning:** {rec['reasoning']}")
                st.write(f"**Risk Verdict:** {rec.get('risk_verdict', 'N/A')}")
                st.markdown('</div>', unsafe_allow_html=True)

            with st.expander("Explainability", expanded=False):
                exp = rec.get("explainability", {})
                st.write("Top reasons")
                st.write(exp.get("top_reasons", []))
                st.write("Key indicator evidence")
                st.json(exp.get("key_indicator_evidence", {}))
                st.write("Risk notes")
                st.write(exp.get("risk_notes", []))

        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

    if auto_suggest:
        symbols = [x.strip() for x in watchlist_raw.split(",") if x.strip()]
        if not symbols:
            st.error("Add at least one symbol in watchlist.")
        else:
            with st.spinner("Running watchlist analysis..."):
                picks_df = _collect_suggestions(symbols, timeframe)
            if picks_df.empty:
                st.warning("No suggestions generated.")
            else:
                st.success(f"Generated suggestions for {len(picks_df)} symbols.")
                st.dataframe(
                    picks_df[
                        [
                            "symbol",
                            "timeframe",
                            "action",
                            "confidence",
                            "risk_verdict",
                            "entry",
                            "stop_loss",
                            "take_profit",
                            "reasoning",
                        ]
                    ],
                    use_container_width=True,
                )
                top = picks_df.head(3)
                st.markdown("**Top 3 Picks**")
                st.dataframe(
                    top[["symbol", "action", "confidence", "risk_verdict", "reasoning"]],
                    use_container_width=True,
                )

    st.markdown("---")
    st.subheader("Historical Recommendations")

    try:
        hist = _api_get("/recommendations", {"symbol": symbol or settings.default_symbol, "timeframe": timeframe, "limit": 30})
        hist_df = pd.DataFrame(hist.get("items", []))
        if hist_df.empty:
            st.info("No recommendations yet.")
        else:
            st.dataframe(hist_df, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not load recommendations: {exc}")

    st.subheader("Audit Logs")
    l1, l2, l3 = st.columns(3)
    with l1:
        log_sev = st.selectbox("Severity", options=["", "INFO", "ERROR"], index=0)
    with l2:
        log_event = st.text_input("Event", value="")
    with l3:
        log_limit = st.number_input("Limit", min_value=1, max_value=500, value=50, step=1)

    try:
        logs = _api_get(
            "/logs",
            {
                "severity": log_sev or None,
                "event": log_event or None,
                "limit": int(log_limit),
            },
        )
        logs_df = pd.DataFrame(logs.get("items", []))
        if logs_df.empty:
            st.info("No logs found for selected filters.")
        else:
            st.dataframe(logs_df, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not load logs: {exc}")


if __name__ == "__main__":
    main()
