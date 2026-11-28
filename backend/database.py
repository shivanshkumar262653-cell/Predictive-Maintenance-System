"""
SQLite persistence layer for prediction history.
Uses the standard library sqlite3 — no ORM dependency required.
"""
from __future__ import annotations

import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.config import load_config
from src.utils.logger import logger

_DB_PATH: str | None = None


def _get_db_path() -> str:
    global _DB_PATH
    if _DB_PATH is None:
        _DB_PATH = load_config()["api"]["db_path"]
    return _DB_PATH


def get_connection() -> sqlite3.Connection:
    """Return a connection with row_factory set to dict-like rows."""
    path = _get_db_path()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create tables if they don’t already exist."""
    ddl = """
    CREATE TABLE IF NOT EXISTS predictions (
        id                INTEGER  PRIMARY KEY AUTOINCREMENT,
        timestamp         TEXT     NOT NULL,
        machine_id        TEXT     DEFAULT 'M-001',
        temperature       REAL,
        vibration         REAL,
        rotational_speed  REAL,
        current           REAL,
        pressure          REAL,
        operating_hours   REAL,
        failure_probability REAL,
        risk_score        REAL,
        risk_level        TEXT,
        recommendation    TEXT,
        key_factors       TEXT,    -- JSON array
        is_simulated      INTEGER  DEFAULT 0
    );
    """
    with get_connection() as conn:
        conn.execute(ddl)
        conn.commit()
    logger.info("Database initialised at %s", _get_db_path())


def insert_prediction(data: dict) -> int:
    """
    Persist one prediction record.

    Returns the new row id.
    """
    sql = """
    INSERT INTO predictions
        (timestamp, machine_id, temperature, vibration, rotational_speed,
         current, pressure, operating_hours, failure_probability,
         risk_score, risk_level, recommendation, key_factors, is_simulated)
    VALUES
        (:timestamp, :machine_id, :temperature, :vibration, :rotational_speed,
         :current, :pressure, :operating_hours, :failure_probability,
         :risk_score, :risk_level, :recommendation, :key_factors, :is_simulated)
    """
    row = {
        "timestamp":           datetime.now(timezone.utc).isoformat(),
        "machine_id":          data.get("machine_id", "M-001"),
        "temperature":         data.get("temperature"),
        "vibration":           data.get("vibration"),
        "rotational_speed":    data.get("rotational_speed"),
        "current":             data.get("current"),
        "pressure":            data.get("pressure"),
        "operating_hours":     data.get("operating_hours"),
        "failure_probability": data.get("failure_probability"),
        "risk_score":          data.get("risk_score"),
        "risk_level":          data.get("risk_level"),
        "recommendation":      data.get("recommendation"),
        "key_factors":         json.dumps(data.get("key_factors", [])),
        "is_simulated":        int(data.get("is_simulated", False)),
    }
    with get_connection() as conn:
        cur = conn.execute(sql, row)
        conn.commit()
        return cur.lastrowid


def fetch_recent_predictions(limit: int = 50) -> list[dict]:
    """Return the most recent `limit` predictions as a list of dicts."""
    sql = """
    SELECT * FROM predictions
    ORDER BY id DESC
    LIMIT ?
    """
    with get_connection() as conn:
        rows = conn.execute(sql, (limit,)).fetchall()
    result = []
    for row in rows:
        d = dict(row)
        d["key_factors"] = json.loads(d["key_factors"] or "[]")
        result.append(d)
    return result


def fetch_stats() -> dict:
    """Return aggregate statistics over stored predictions."""
    sql = """
    SELECT
        COUNT(*) AS total,
        SUM(CASE WHEN risk_level = 'HEALTHY' THEN 1 ELSE 0 END) AS healthy,
        SUM(CASE WHEN risk_level = 'LOW'     THEN 1 ELSE 0 END) AS low_risk,
        SUM(CASE WHEN risk_level IN ('MODERATE') THEN 1 ELSE 0 END) AS moderate,
        SUM(CASE WHEN risk_level = 'HIGH'    THEN 1 ELSE 0 END) AS high_risk,
        SUM(CASE WHEN risk_level = 'CRITICAL'THEN 1 ELSE 0 END) AS critical,
        AVG(failure_probability) AS avg_failure_prob,
        AVG(risk_score)          AS avg_risk_score
    FROM predictions
    """
    with get_connection() as conn:
        row = conn.execute(sql).fetchone()
    return dict(row) if row else {}
