"""
SQLite Metadata Database.

Stores pipeline execution history, source metadata, and audit trails.
MVP uses SQLite; production migrates to PostgreSQL (same SQL, different driver).
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path

from src.config.settings import settings


DB_PATH = Path("./data/platform.db")


def get_connection() -> sqlite3.Connection:
    """Get a SQLite connection, creating the DB if needed."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create database tables if they don't exist."""
    conn = get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS pipeline_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vertical TEXT NOT NULL,
            week_id TEXT NOT NULL,
            status TEXT NOT NULL,
            started_at TEXT NOT NULL,
            completed_at TEXT,
            sources_collected INTEGER DEFAULT 0,
            sources_validated INTEGER DEFAULT 0,
            case_studies_found INTEGER DEFAULT 0,
            risks_found INTEGER DEFAULT 0,
            report_word_count INTEGER DEFAULT 0,
            report_path TEXT,
            errors TEXT,
            execution_log TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS sources (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT NOT NULL,
            title TEXT,
            domain TEXT,
            vertical TEXT,
            week_id TEXT,
            credibility_score REAL,
            fact_check_status TEXT,
            content_hash TEXT,
            collected_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(url, week_id)
        );
        
        CREATE INDEX IF NOT EXISTS idx_runs_vertical_week 
            ON pipeline_runs(vertical, week_id);
        CREATE INDEX IF NOT EXISTS idx_sources_vertical_week 
            ON sources(vertical, week_id);
    """)
    conn.commit()
    conn.close()


def log_pipeline_run(state: dict):
    """Record a pipeline run in the database."""
    conn = get_connection()
    conn.execute(
        """INSERT INTO pipeline_runs 
           (vertical, week_id, status, started_at, completed_at,
            sources_collected, sources_validated, case_studies_found,
            risks_found, report_word_count, errors, execution_log)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            state.get("vertical", ""),
            state.get("week_id", ""),
            state.get("status", ""),
            state.get("started_at", ""),
            state.get("completed_at", ""),
            len(state.get("raw_sources", [])),
            len(state.get("validated_sources", [])),
            len(state.get("case_studies", [])),
            len(state.get("risks", [])),
            len(state.get("final_report", "").split()),
            json.dumps(state.get("errors", [])),
            json.dumps(state.get("execution_log", [])),
        ),
    )
    conn.commit()
    conn.close()


def get_prior_runs(vertical: str, limit: int = 12) -> list[dict]:
    """Get recent pipeline runs for trend analysis."""
    conn = get_connection()
    rows = conn.execute(
        """SELECT * FROM pipeline_runs 
           WHERE vertical = ? 
           ORDER BY created_at DESC LIMIT ?""",
        (vertical, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
