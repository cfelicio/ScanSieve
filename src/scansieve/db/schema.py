"""SQLite schema definition and connection helpers for ScanSieve."""

from __future__ import annotations

import contextlib
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS roots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    label TEXT,
    is_online INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_scanned_at TEXT
);

CREATE TABLE IF NOT EXISTS source_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    root_id INTEGER NOT NULL REFERENCES roots(id) ON DELETE CASCADE,
    rel_path TEXT NOT NULL,
    abs_path_norm TEXT NOT NULL,
    file_size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    sha256_head TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('active', 'offline', 'error')),
    width INTEGER,
    height INTEGER,
    bit_depth INTEGER,
    channels INTEGER,
    has_ir_channel INTEGER NOT NULL DEFAULT 0,
    icc_name TEXT,
    icc_bytes BLOB,
    scanner_make TEXT,
    scanner_model TEXT,
    scanner_software TEXT,
    scan_datetime TEXT,
    dpi_x REAL,
    dpi_y REAL,
    is_multiframe INTEGER NOT NULL DEFAULT 0,
    geometry_analyzed_at TEXT,
    preview_rel_path TEXT,
    proxy_rel_path TEXT,
    error_message TEXT,
    UNIQUE(root_id, rel_path)
);

CREATE INDEX IF NOT EXISTS idx_source_files_root_status
    ON source_files(root_id, status);

CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file_id INTEGER NOT NULL REFERENCES source_files(id) ON DELETE CASCADE,
    frame_index INTEGER NOT NULL DEFAULT 0,
    crop_x REAL NOT NULL DEFAULT 0.0,
    crop_y REAL NOT NULL DEFAULT 0.0,
    crop_w REAL NOT NULL DEFAULT 1.0,
    crop_h REAL NOT NULL DEFAULT 1.0,
    deskew_deg REAL NOT NULL DEFAULT 0.0,
    crop_confidence REAL NOT NULL DEFAULT 1.0,
    rotation_deg INTEGER NOT NULL DEFAULT 0 CHECK(rotation_deg IN (0, 90, 180, 270)),
    rotation_confidence REAL NOT NULL DEFAULT 1.0,
    is_bw INTEGER NOT NULL DEFAULT 0,
    is_uninverted_neg INTEGER NOT NULL DEFAULT 0,
    recipe_json TEXT NOT NULL DEFAULT '{}',
    date_raw_text TEXT,
    date_iso TEXT,
    date_source TEXT NOT NULL DEFAULT 'none' CHECK(date_source IN ('vlm', 'roll_propagated', 'manual', 'none')),
    date_ambiguous INTEGER NOT NULL DEFAULT 0,
    date_confidence REAL NOT NULL DEFAULT 0.0,
    needs_review INTEGER NOT NULL DEFAULT 0,
    review_reasons_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'approved', 'rejected')),
    vlm_notes TEXT,
    vlm_analyzed_at TEXT,
    updated_at TEXT NOT NULL,
    revision INTEGER NOT NULL DEFAULT 0,
    UNIQUE(source_file_id, frame_index)
);

CREATE INDEX IF NOT EXISTS idx_frames_source
    ON frames(source_file_id);
CREATE INDEX IF NOT EXISTS idx_frames_status_review
    ON frames(status, needs_review);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_type TEXT NOT NULL CHECK(job_type IN ('scan', 'analyze_geometry', 'analyze_vlm', 'ai_download', 'export')),
    status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    total_items INTEGER NOT NULL DEFAULT 0,
    completed_items INTEGER NOT NULL DEFAULT 0,
    failed_items INTEGER NOT NULL DEFAULT 0,
    message TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS export_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    destination_path TEXT NOT NULL,
    profile_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'completed', 'failed', 'partial')),
    total_items INTEGER NOT NULL DEFAULT 0,
    completed_items INTEGER NOT NULL DEFAULT 0,
    failed_items INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS export_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES export_runs(id) ON DELETE CASCADE,
    frame_id INTEGER NOT NULL REFERENCES frames(id) ON DELETE CASCADE,
    master_path TEXT,
    viewing_path TEXT,
    status TEXT NOT NULL DEFAULT 'queued' CHECK(status IN ('queued', 'done', 'failed')),
    error_message TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    UNIQUE(run_id, frame_id)
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def connect_db(db_path: Path) -> sqlite3.Connection:
    """Open a WAL-mode SQLite connection with foreign keys enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 30000;")
    return conn


def init_schema(db_path: Path) -> None:
    """Create all catalog tables and indexes idempotently."""
    with contextlib.closing(connect_db(db_path)) as conn:
        conn.executescript(SCHEMA_SQL)
        # Migrate existing Phase 1-3 frames table if it lacks vlm_analyzed_at
        frame_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(frames)").fetchall()}
        if "vlm_analyzed_at" not in frame_cols:
            conn.execute("ALTER TABLE frames ADD COLUMN vlm_analyzed_at TEXT")
            conn.commit()
        # Migrate existing source_files table if it lacks geometry_analyzed_at
        sf_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(source_files)").fetchall()}
        if "geometry_analyzed_at" not in sf_cols:
            now_iso = datetime.now(UTC).isoformat(timespec="seconds")
            conn.execute("ALTER TABLE source_files ADD COLUMN geometry_analyzed_at TEXT")
            has_geom_cols = {"recipe_json", "crop_x", "crop_y", "crop_w", "crop_h", "deskew_deg"}.issubset(
                frame_cols
            )
            if has_geom_cols:
                conn.execute(
                    """
                    UPDATE source_files
                    SET geometry_analyzed_at = COALESCE(
                        (SELECT MAX(f.updated_at) FROM frames f WHERE f.source_file_id = source_files.id),
                        ?
                    )
                    WHERE EXISTS (
                        SELECT 1 FROM frames f
                        WHERE f.source_file_id = source_files.id
                          AND (
                              f.recipe_json != '{}'
                              OR f.crop_x != 0.0
                              OR f.crop_y != 0.0
                              OR f.crop_w != 1.0
                              OR f.crop_h != 1.0
                              OR f.deskew_deg != 0.0
                          )
                    ) OR (
                        SELECT COUNT(*) FROM frames f WHERE f.source_file_id = source_files.id
                    ) > 1
                    """,
                    (now_iso,),
                )
            else:
                conn.execute(
                    """
                    UPDATE source_files
                    SET geometry_analyzed_at = COALESCE(
                        (SELECT MAX(f.updated_at) FROM frames f WHERE f.source_file_id = source_files.id),
                        ?
                    )
                    WHERE (
                        SELECT COUNT(*) FROM frames f WHERE f.source_file_id = source_files.id
                    ) > 1
                    """,
                    (now_iso,),
                )
            conn.commit()
        # Migrate existing Phase 1-3 jobs table if it lacks 'ai_download' in CHECK constraint
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'jobs'"
        ).fetchone()
        if row is not None and row["sql"] and "'ai_download'" not in str(row["sql"]):
            if conn.in_transaction:
                conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    CREATE TABLE jobs_v2 (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_type TEXT NOT NULL CHECK(job_type IN ('scan', 'analyze_geometry', 'analyze_vlm', 'ai_download', 'export')),
                        status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
                        total_items INTEGER NOT NULL DEFAULT 0,
                        completed_items INTEGER NOT NULL DEFAULT 0,
                        failed_items INTEGER NOT NULL DEFAULT 0,
                        message TEXT,
                        started_at TEXT NOT NULL,
                        finished_at TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO jobs_v2 (id, job_type, status, total_items, completed_items, failed_items, message, started_at, finished_at)
                    SELECT id, job_type, status, total_items, completed_items, failed_items, message, started_at, finished_at FROM jobs
                    """
                )
                conn.execute("DROP TABLE jobs")
                conn.execute("ALTER TABLE jobs_v2 RENAME TO jobs")
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        if conn.in_transaction:
            conn.commit()
