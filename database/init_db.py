"""Idempotent DB bootstrap script."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config import load_settings
from database.db import init_db


def main() -> None:
    settings = load_settings()
    init_db(settings)
    print(f"Database initialized: {settings.db_path}")


if __name__ == "__main__":
    main()
