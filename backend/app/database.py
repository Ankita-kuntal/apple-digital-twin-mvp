"""SQLite digital twin persistence (replaces IoT stream with API + CSV replay)."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app.config import ROOT

DB_PATH = ROOT / "data" / "twin.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS blocks (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    temp_c REAL,
    humidity_pct REAL,
    rain_mm_24h REAL,
    soil_moisture_pct REAL,
    last_weather_sync TEXT
);

CREATE TABLE IF NOT EXISTS diagnoses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    block_id TEXT,
    disease_label TEXT,
    confidence REAL,
    mode TEXT,
    filename TEXT,
    image_source TEXT DEFAULT 'upload',
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS farmer_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    block_id TEXT,
    channel TEXT,
    message TEXT,
    phone_masked TEXT,
    created_at TEXT
);
"""

INITIAL_BLOCKS = [
    ("block-a", "North slope", 14.2, 78, 6.5, 42),
    ("block-b", "Valley floor", 16.1, 85, 12.0, 58),
    ("block-c", "Ridge east", 13.0, 72, 2.0, 35),
]


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _conn() as conn:
        conn.executescript(SCHEMA)
        for row in INITIAL_BLOCKS:
            conn.execute(
                """
                INSERT OR IGNORE INTO blocks
                (id, name, temp_c, humidity_pct, rain_mm_24h, soil_moisture_pct, last_weather_sync)
                VALUES (?, ?, ?, ?, ?, ?, NULL)
                """,
                row,
            )


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def row_to_block(row: sqlite3.Row, last_diagnosis: dict | None = None) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "weather": {
            "temp_c": row["temp_c"],
            "humidity_pct": row["humidity_pct"],
            "rain_mm_24h": row["rain_mm_24h"],
        },
        "soil_moisture_pct": row["soil_moisture_pct"],
        "last_weather_sync": row["last_weather_sync"],
        "last_diagnosis": last_diagnosis,
    }


def list_blocks() -> list[dict]:
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM blocks ORDER BY id").fetchall()
        out = []
        for row in rows:
            diag = conn.execute(
                """
                SELECT disease_label, confidence, mode, filename, image_source, created_at
                FROM diagnoses WHERE block_id = ? ORDER BY id DESC LIMIT 1
                """,
                (row["id"],),
            ).fetchone()
            last = dict(diag) if diag else None
            out.append(row_to_block(row, last))
        return out


def get_block(block_id: str) -> dict | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM blocks WHERE id = ?", (block_id,)).fetchone()
        if not row:
            return None
        diag = conn.execute(
            """
            SELECT disease_label, confidence, mode, filename, image_source, created_at
            FROM diagnoses WHERE block_id = ? ORDER BY id DESC LIMIT 1
            """,
            (block_id,),
        ).fetchone()
        return row_to_block(row, dict(diag) if diag else None)


def update_block_weather(
    block_id: str,
    temp_c: float,
    humidity_pct: float,
    rain_mm_24h: float,
    soil_moisture_pct: float | None = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        if soil_moisture_pct is None:
            conn.execute(
                """
                UPDATE blocks SET temp_c=?, humidity_pct=?, rain_mm_24h=?, last_weather_sync=?
                WHERE id=?
                """,
                (temp_c, humidity_pct, rain_mm_24h, now, block_id),
            )
        else:
            conn.execute(
                """
                UPDATE blocks SET temp_c=?, humidity_pct=?, rain_mm_24h=?,
                soil_moisture_pct=?, last_weather_sync=? WHERE id=?
                """,
                (temp_c, humidity_pct, rain_mm_24h, soil_moisture_pct, now, block_id),
            )


def update_block_moisture(block_id: str, soil_moisture_pct: float) -> None:
    with _conn() as conn:
        conn.execute(
            "UPDATE blocks SET soil_moisture_pct=? WHERE id=?",
            (soil_moisture_pct, block_id),
        )


def attach_diagnosis(
    block_id: str,
    diagnosis: dict,
    filename: str | None = None,
    image_source: str = "upload",
) -> dict | None:
    if get_block(block_id) is None:
        return None
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO diagnoses
            (block_id, disease_label, confidence, mode, filename, image_source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                block_id,
                diagnosis.get("disease_label"),
                diagnosis.get("confidence"),
                diagnosis.get("mode"),
                filename,
                image_source,
                now,
            ),
        )
    return get_block(block_id)


def list_diagnoses(limit: int = 20) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM diagnoses ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def save_farmer_alert(block_id: str, channel: str, message: str, phone: str) -> dict:
    masked = f"***{phone[-4:]}" if len(phone) >= 4 else "****"
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO farmer_alerts (block_id, channel, message, phone_masked, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (block_id, channel, message, masked, now),
        )
        alert_id = cur.lastrowid
    return {
        "id": alert_id,
        "block_id": block_id,
        "channel": channel,
        "message": message,
        "phone_masked": masked,
        "status": "queued_mock",
        "created_at": now,
    }


def list_alerts(limit: int = 10) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM farmer_alerts ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]