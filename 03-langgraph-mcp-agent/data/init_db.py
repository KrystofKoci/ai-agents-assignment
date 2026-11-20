"""Create data/leads.db from data/seed.sql.

Usage:
    python data/init_db.py            # create the database if it does not exist
    python data/init_db.py --force    # recreate it from scratch
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
DB_PATH = DATA_DIR / "leads.db"
SEED_PATH = DATA_DIR / "seed.sql"


def init_db(db_path: Path = DB_PATH, force: bool = False) -> bool:
    """Build the database. Returns True if it was (re)created, False if it already existed."""
    if db_path.exists():
        if not force:
            return False
        db_path.unlink()
    connection = sqlite3.connect(db_path)
    try:
        connection.executescript(SEED_PATH.read_text(encoding="utf-8"))
        connection.commit()
    finally:
        connection.close()
    return True


if __name__ == "__main__":
    created = init_db(force="--force" in sys.argv[1:])
    print(f"created {DB_PATH}" if created else f"{DB_PATH} already exists (use --force to recreate)")
