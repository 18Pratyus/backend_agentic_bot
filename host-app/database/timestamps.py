"""SQLite's DEFAULT (datetime('now')) only fires on INSERT — there's no
ON UPDATE clause in SQLite DDL — so any UPDATE that should bump a timestamp
column has to set it explicitly. This matches the exact format SQLite's own
datetime('now') produces (UTC, 'YYYY-MM-DD HH:MM:SS') so rows written by
either this backend or Next.js stay directly comparable.
"""

from datetime import datetime, timezone


def now_sqlite_format() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
