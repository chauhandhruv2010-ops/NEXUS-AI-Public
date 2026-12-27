
import os
import sqlite3
import psycopg
from psycopg.rows import dict_row

SQLITE_PATH = os.path.join(
    os.path.dirname(__file__),
    "nexus.db"
)

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL environment variable missing")

source = sqlite3.connect(SQLITE_PATH)
source.row_factory = sqlite3.Row

target = psycopg.connect(
    DATABASE_URL,
    row_factory=dict_row
)

try:
    reports = source.execute(
        "SELECT * FROM reports"
    ).fetchall()

    columns = {row["name"] for row in source.execute(
        "PRAGMA table_info(reports)"
    )}

    with target:
        with target.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS reports (
                    id BIGSERIAL PRIMARY KEY,
                    issue TEXT NOT NULL,
                    location TEXT NOT NULL,
                    submitted_at TIMESTAMPTZ,
                    review_status TEXT DEFAULT 'Pending',
                    latitude DOUBLE PRECISION,
                    longitude DOUBLE PRECISION
                )
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS location_cache (
                    location TEXT PRIMARY KEY,
                    latitude DOUBLE PRECISION,
                    longitude DOUBLE PRECISION,
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                )
            """)

            for row in reports:
                data = dict(row)

                cur.execute("""
                    INSERT INTO reports
                    (id, issue, location, submitted_at,
                     review_status, latitude, longitude)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO NOTHING
                """, (
                    data["id"],
                    data["issue"],
                    data["location"],
                    data.get("submitted_at"),
                    data.get("review_status", "Pending"),
                    data.get("latitude"),
                    data.get("longitude")
                ))

            cache_columns = {
                row["name"] for row in source.execute(
                    "PRAGMA table_info(location_cache)"
                )
            }

            if "location_cache" in [
                row["name"] for row in source.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            ]:
                cache_rows = source.execute(
                    "SELECT * FROM location_cache"
                ).fetchall()

                for row in cache_rows:
                    data = dict(row)
                    cur.execute("""
                        INSERT INTO location_cache
                        (location, latitude, longitude, updated_at)
                        VALUES (%s, %s, %s, NOW())
                        ON CONFLICT (location) DO NOTHING
                    """, (
                        data["location"],
                        data.get("latitude"),
                        data.get("longitude")
                    ))

            cur.execute("""
                SELECT setval(
                    pg_get_serial_sequence('reports', 'id'),
                    COALESCE((SELECT MAX(id) FROM reports), 1),
                    EXISTS(SELECT 1 FROM reports)
                )
            """)

    print(f"Migration complete! {len(reports)} local reports checked.")

finally:
    source.close()
    target.close()
