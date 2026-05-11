"""Database helpers."""

from database.db import (
    fetch_latest_recommendations,
    fetch_logs,
    init_db,
    insert_log_entry,
    insert_recommendation,
)

__all__ = [
    "init_db",
    "insert_recommendation",
    "fetch_latest_recommendations",
    "insert_log_entry",
    "fetch_logs",
]
