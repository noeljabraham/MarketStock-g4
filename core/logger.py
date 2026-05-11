"""Logging and audit helpers for file + SQLite event mirroring."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from typing import Any

from core.config import Settings
from database.db import insert_log_entry


EVENT_DATA_FETCH = "DATA_FETCH"
EVENT_INDICATORS_CALCULATED = "INDICATORS_CALCULATED"
EVENT_AI_RESPONSE = "AI_RESPONSE"
EVENT_RISK_VALIDATION = "RISK_VALIDATION"
EVENT_RECOMMENDATION_EMITTED = "RECOMMENDATION_EMITTED"
EVENT_ERROR = "ERROR"

VALID_EVENTS = {
    EVENT_DATA_FETCH,
    EVENT_INDICATORS_CALCULATED,
    EVENT_AI_RESPONSE,
    EVENT_RISK_VALIDATION,
    EVENT_RECOMMENDATION_EMITTED,
    EVENT_ERROR,
}


class JsonPayloadFormatter(logging.Formatter):
    """Emit structured log lines with a JSON payload field."""

    def format(self, record: logging.LogRecord) -> str:
        payload = getattr(record, "payload", {})
        if not isinstance(payload, dict):
            payload = {"raw_payload": str(payload)}

        line = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "event": getattr(record, "event", None),
            "payload": payload,
        }
        return json.dumps(line, separators=(",", ":"))


def get_logger(settings: Settings, logger_name: str = "trading_advisor") -> logging.Logger:
    settings.log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    handler = RotatingFileHandler(
        settings.log_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    handler.setFormatter(JsonPayloadFormatter())
    logger.addHandler(handler)
    return logger


def _level_for_event(event: str) -> int:
    if event == EVENT_ERROR:
        return logging.ERROR
    return logging.INFO


def log_event(
    settings: Settings,
    logger: logging.Logger,
    *,
    event: str,
    message: str,
    payload: dict[str, Any] | None = None,
    severity: str | None = None,
) -> None:
    if event not in VALID_EVENTS:
        raise ValueError(f"Unknown log event: {event}")

    payload = payload or {}
    sev = severity or ("ERROR" if event == EVENT_ERROR else "INFO")
    level = _level_for_event(event)

    logger.log(level, message, extra={"event": event, "payload": payload})

    insert_log_entry(
        settings,
        event=event,
        severity=sev,
        context={"message": message, "payload": payload},
        timestamp=datetime.now(timezone.utc),
    )
