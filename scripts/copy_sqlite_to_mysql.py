"""Copy existing SQLite data into an empty MySQL schema.

This script is deliberately simple and safe:

* SQLite is opened READ-ONLY. The existing database and user data are never
  modified, dropped or deleted.
* It is a DRY RUN unless you pass ``--apply``. A dry run only reads SQLite and
  prints the row counts that would be copied.
* Rows are inserted in foreign-key-safe order (parents before children), with
  their original primary keys, so every relationship stays valid.
* It refuses to write if any target MySQL table already has rows. It never
  drops or resets tables.
* The ``alembic_version`` table is skipped: create the schema on MySQL first
  with ``flask db upgrade``, which writes that table itself.

Example (run from the project folder)::

    python scripts/copy_sqlite_to_mysql.py --mysql-url "mysql+pymysql://..." --dry-run
    python scripts/copy_sqlite_to_mysql.py --mysql-url "mysql+pymysql://..." --apply
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.types import DateTime, JSON

# Make ``app`` importable when this file is run directly from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.extensions import db  # noqa: E402  (path setup must happen first)
import app.models  # noqa: E402,F401  (registers all tables on db.metadata)

# Parents first, children last. Each foreign key points to an earlier table.
TABLE_ORDER = [
    "users",
    "questions",
    "job_descriptions",
    "resumes",
    "candidate_profiles",
    "interview_sessions",
    "job_requirements",
    "resume_facts",
    "session_questions",
    "candidate_answers",
    "answer_evaluations",
    "knowledge_documents",
]


def _convert_value(value, column):
    """Convert SQLite's stored text back into a Python value for MySQL."""
    if value is None:
        return None
    if isinstance(column.type, JSON) and isinstance(value, str):
        return json.loads(value) if value.strip() else None
    if isinstance(column.type, DateTime) and isinstance(value, str):
        return datetime.fromisoformat(value)
    return value


def read_sqlite_rows(sqlite_path: Path) -> dict[str, list[dict]]:
    """Read every row from SQLite using a read-only connection."""
    uri = f"file:{sqlite_path}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    result = {}
    try:
        for table_name in TABLE_ORDER:
            table = db.metadata.tables[table_name]
            # A plain sqlite cursor keeps this read simple and read-only.
            # SQLAlchemy is used only for the target (MySQL) inserts.
            cursor = connection.execute(f'SELECT * FROM "{table_name}" ORDER BY id')
            columns = {col.name: col for col in table.columns}
            rows = []
            for record in cursor.fetchall():
                rows.append({
                    name: _convert_value(record[name], columns[name])
                    for name in record.keys()
                })
            result[table_name] = rows
    finally:
        connection.close()
    return result


def check_mysql_is_empty(engine) -> None:
    """Refuse to write into a schema that already contains data."""
    inspector = inspect(engine)
    existing = set(inspector.get_table_names())
    missing = [name for name in TABLE_ORDER if name not in existing]
    if missing:
        raise RuntimeError(
            "MySQL schema is missing tables: " + ", ".join(missing) +
            ". Run 'python -m flask --app run db upgrade' against MySQL first."
        )
    with engine.connect() as connection:
        for name in TABLE_ORDER:
            # MySQL uses backticks for identifiers (double quotes are strings).
            count = connection.execute(text(f"SELECT COUNT(*) FROM `{name}`")).scalar()
            if count:
                raise RuntimeError(
                    f"MySQL table {name!r} already has {count} rows. "
                    "This script will not append to or overwrite existing data."
                )


def copy_rows(engine, rows_by_table: dict[str, list[dict]]) -> None:
    """Insert all rows in one transaction; a failure rolls everything back."""
    with engine.begin() as connection:
        for name in TABLE_ORDER:
            rows = rows_by_table[name]
            if not rows:
                continue
            connection.execute(db.metadata.tables[name].insert(), rows)
            print(f"  copied {len(rows):4d} rows -> {name}")


def verify_counts(engine, rows_by_table: dict[str, list[dict]]) -> None:
    """Print a side-by-side row-count comparison after copying."""
    print("\nRow counts (SQLite / MySQL):")
    with engine.connect() as connection:
        for name in TABLE_ORDER:
            mysql_count = connection.execute(text(f"SELECT COUNT(*) FROM `{name}`")).scalar()
            sqlite_count = len(rows_by_table[name])
            flag = "OK" if mysql_count == sqlite_count else "MISMATCH"
            print(f"  {name:24s} {sqlite_count:4d} / {mysql_count:4d}  {flag}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sqlite-path",
        default=str(PROJECT_ROOT / "interview.db"),
        help="existing SQLite file (opened read-only)",
    )
    parser.add_argument(
        "--mysql-url",
        required=True,
        help="SQLAlchemy MySQL URL, e.g. mysql+pymysql://user:pass@host:3306/db?charset=utf8mb4",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="explicitly request a dry run (this is the default; no MySQL writes)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="actually write to MySQL (without this flag the script is a dry run)",
    )
    args = parser.parse_args()

    if not args.mysql_url.startswith("mysql+pymysql://"):
        parser.error("--mysql-url must be a mysql+pymysql:// URL")

    sqlite_path = Path(args.sqlite_path).resolve()
    if not sqlite_path.is_file():
        parser.error(f"SQLite file not found: {sqlite_path}")

    print(f"Reading SQLite read-only: {sqlite_path}")
    rows_by_table = read_sqlite_rows(sqlite_path)
    print("\nRows that would be copied:")
    for name in TABLE_ORDER:
        print(f"  {name:24s} {len(rows_by_table[name]):4d}")

    if not args.apply:
        print("\nDRY RUN only. Nothing was written. Re-run with --apply after approval.")
        return

    print("\nOpening MySQL connection and checking target schema...")
    engine = create_engine(args.mysql_url)
    check_mysql_is_empty(engine)
    print("Copying rows in foreign-key-safe order...")
    copy_rows(engine, rows_by_table)
    verify_counts(engine, rows_by_table)
    print("\nDone. The SQLite database was not modified.")


if __name__ == "__main__":
    main()
