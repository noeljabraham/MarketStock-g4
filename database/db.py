"""SQLite initialization and data access for recommendations and logs."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from core.config import Settings


def _to_iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def get_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA journal_mode=MEMORY")
    return conn


def init_db(settings: Settings) -> None:
    with get_connection(settings.db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                action TEXT NOT NULL,
                confidence REAL NOT NULL,
                entry REAL,
                stop_loss REAL,
                take_profit REAL,
                reasoning TEXT NOT NULL,
                indicator_snapshot TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event TEXT NOT NULL,
                severity TEXT NOT NULL,
                context_json TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_recommendations_symbol_timeframe_created
            ON recommendations(symbol, timeframe, created_at DESC)
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_logs_event_severity_timestamp
            ON logs(event, severity, timestamp DESC)
            """
        )
        conn.commit()


def insert_recommendation(
    settings: Settings,
    *,
    symbol: str,
    timeframe: str,
    action: str,
    confidence: float,
    entry: float | None,
    stop_loss: float | None,
    take_profit: float | None,
    reasoning: str,
    indicator_snapshot: dict[str, Any],
    created_at: Any,
) -> int:
    payload = (
        symbol,
        timeframe,
        action,
        confidence,
        entry,
        stop_loss,
        take_profit,
        reasoning,
        json.dumps(indicator_snapshot, separators=(",", ":")),
        _to_iso(created_at),
    )

    with get_connection(settings.db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO recommendations (
                symbol, timeframe, action, confidence,
                entry, stop_loss, take_profit,
                reasoning, indicator_snapshot, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_latest_recommendations(
    settings: Settings,
    *,
    symbol: str,
    timeframe: str,
    limit: int = 20,
) -> list[dict[str, Any]]:
    with get_connection(settings.db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, symbol, timeframe, action, confidence,
                   entry, stop_loss, take_profit,
                   reasoning, indicator_snapshot, created_at
            FROM recommendations
            WHERE symbol = ? AND timeframe = ?
            ORDER BY datetime(created_at) DESC
            LIMIT ?
            """,
            (symbol, timeframe, limit),
        ).fetchall()

    output: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["indicator_snapshot"] = json.loads(item["indicator_snapshot"])
        output.append(item)
    return output


def insert_log_entry(
    settings: Settings,
    *,
    event: str,
    severity: str,
    context: dict[str, Any],
    timestamp: Any,
) -> int:
    with get_connection(settings.db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO logs (event, severity, context_json, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (
                event,
                severity,
                json.dumps(context, separators=(",", ":")),
                _to_iso(timestamp),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_logs(
    settings: Settings,
    *,
    severity: str | None = None,
    event: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    query = """
        SELECT id, event, severity, context_json, timestamp
        FROM logs
    """
    clauses: list[str] = []
    params: list[Any] = []

    if severity:
        clauses.append("severity = ?")
        params.append(severity)
    if event:
        clauses.append("event = ?")
        params.append(event)

    if clauses:
        query += " WHERE " + " AND ".join(clauses)

    query += " ORDER BY datetime(timestamp) DESC LIMIT ?"
    params.append(limit)

    with get_connection(settings.db_path) as conn:
        rows = conn.execute(query, params).fetchall()

    output: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["context_json"] = json.loads(item["context_json"])
        output.append(item)
    return output
