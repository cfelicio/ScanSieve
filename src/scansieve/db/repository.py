"""SQLite catalog repository for ScanSieve."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scansieve.db.schema import connect_db, init_schema

_SQLITE_IN_CHUNK_SIZE = 500


def _chunked[T](items: list[T], size: int = _SQLITE_IN_CHUNK_SIZE) -> Iterator[list[T]]:
    """Yield slices of at most ``size`` items to stay safely below SQLite variable limits."""
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def normalize_abs_path(path: Path | str) -> str:
    """Normalize an absolute path consistently for catalog keys."""
    resolved = str(Path(path).resolve())
    return os.path.normcase(os.path.normpath(resolved))


@dataclass(frozen=True, slots=True)
class SourceFileSnapshot:
    """Lightweight representation of a cataloged source file for diffing."""

    id: int
    rel_path: str
    file_size: int
    mtime_ns: int
    sha256_head: str
    status: str
    preview_rel_path: str | None
    proxy_rel_path: str | None


@dataclass(frozen=True, slots=True)
class FrameAnalysisPayload:
    """Geometry and image-state analysis output for one virtual frame."""

    frame_index: int
    crop_x: float
    crop_y: float
    crop_w: float
    crop_h: float
    deskew_deg: float
    crop_confidence: float
    is_bw: bool
    is_uninverted_neg: bool
    recipe_json: str
    needs_review: bool
    review_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SourceIngestPayload:
    """Metadata and preview paths produced when ingesting a source scan."""

    root_id: int
    rel_path: str
    abs_path_norm: str
    file_size: int
    mtime_ns: int
    sha256_head: str
    status: str
    width: int | None = None
    height: int | None = None
    bit_depth: int | None = None
    channels: int | None = None
    has_ir_channel: bool = False
    icc_name: str | None = None
    icc_bytes: bytes | None = None
    scanner_make: str | None = None
    scanner_model: str | None = None
    scanner_software: str | None = None
    scan_datetime: str | None = None
    dpi_x: float | None = None
    dpi_y: float | None = None
    is_multiframe: bool = False
    preview_rel_path: str | None = None
    proxy_rel_path: str | None = None
    error_message: str | None = None


class CatalogRepository:
    """Transactional data access layer over the ScanSieve SQLite catalog."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        init_schema(self.db_path)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a managed SQLite connection committing on success."""
        conn = connect_db(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def upsert_root(self, root_path: Path, label: str | None = None) -> int:
        """Insert or update a root directory and mark it online."""
        norm = normalize_abs_path(root_path)
        display_label = label or root_path.resolve().name or norm
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO roots (path, label, is_online, created_at)
                VALUES (?, ?, 1, ?)
                ON CONFLICT(path) DO UPDATE SET
                    is_online = 1,
                    label = COALESCE(roots.label, excluded.label)
                """,
                (norm, display_label, now),
            )
            row = conn.execute(
                "SELECT id FROM roots WHERE path = ?",
                (norm,),
            ).fetchone()
            if row is None:
                raise RuntimeError(f"Failed to retrieve upserted root for {norm}")
            return int(row["id"])

    def get_root_by_path(self, root_path: Path) -> sqlite3.Row | None:
        """Look up a root record by normalized path."""
        norm = normalize_abs_path(root_path)
        with self.connection() as conn:
            return conn.execute(
                "SELECT * FROM roots WHERE path = ?",
                (norm,),
            ).fetchone()

    def mark_root_online(
        self, root_id: int, is_online: bool, scanned: bool = False
    ) -> None:
        """Update root availability and optionally last_scanned_at."""
        with self.connection() as conn:
            if scanned:
                conn.execute(
                    "UPDATE roots SET is_online = ?, last_scanned_at = ? WHERE id = ?",
                    (1 if is_online else 0, utc_now_iso(), root_id),
                )
            else:
                conn.execute(
                    "UPDATE roots SET is_online = ? WHERE id = ?",
                    (1 if is_online else 0, root_id),
                )

    def delete_root(self, root_id: int) -> dict[str, Any] | None:
        """Remove a root and its cataloged source_files/frames (never touches source files on disk)."""
        with self.connection() as conn:
            root_row = conn.execute(
                "SELECT id, path, label FROM roots WHERE id = ?",
                (root_id,),
            ).fetchone()
            if root_row is None:
                return None

            sf_rows = conn.execute(
                "SELECT id, preview_rel_path, proxy_rel_path FROM source_files WHERE root_id = ?",
                (root_id,),
            ).fetchall()
            frame_rows = conn.execute(
                """
                SELECT f.id
                FROM frames f
                JOIN source_files sf ON sf.id = f.source_file_id
                WHERE sf.root_id = ?
                """,
                (root_id,),
            ).fetchall()

            preview_rel_paths: list[str] = []
            for sf in sf_rows:
                if sf["preview_rel_path"]:
                    preview_rel_paths.append(str(sf["preview_rel_path"]))
                if sf["proxy_rel_path"]:
                    preview_rel_paths.append(str(sf["proxy_rel_path"]))

            frame_ids = [int(r["id"]) for r in frame_rows]
            conn.execute("DELETE FROM roots WHERE id = ?", (root_id,))

            return {
                "id": int(root_row["id"]),
                "path": str(root_row["path"]),
                "label": str(root_row["label"] or ""),
                "source_file_ids": [int(sf["id"]) for sf in sf_rows],
                "frame_ids": frame_ids,
                "preview_rel_paths": preview_rel_paths,
            }

    def get_source_snapshots_for_root(
        self, root_id: int
    ) -> dict[str, SourceFileSnapshot]:
        """Return existing source files keyed by rel_path for incremental scanning."""
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, rel_path, file_size, mtime_ns, sha256_head, status,
                       preview_rel_path, proxy_rel_path
                FROM source_files
                WHERE root_id = ?
                """,
                (root_id,),
            ).fetchall()
        return {
            str(r["rel_path"]): SourceFileSnapshot(
                id=int(r["id"]),
                rel_path=str(r["rel_path"]),
                file_size=int(r["file_size"]),
                mtime_ns=int(r["mtime_ns"]),
                sha256_head=str(r["sha256_head"]),
                status=str(r["status"]),
                preview_rel_path=r["preview_rel_path"],
                proxy_rel_path=r["proxy_rel_path"],
            )
            for r in rows
        }

    def upsert_source_and_ensure_frame(self, payload: SourceIngestPayload) -> int:
        """Insert or update a source file and create a default full-frame row if none exists."""
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO source_files (
                    root_id, rel_path, abs_path_norm, file_size, mtime_ns, sha256_head,
                    status, width, height, bit_depth, channels, has_ir_channel,
                    icc_name, icc_bytes, scanner_make, scanner_model, scanner_software,
                    scan_datetime, dpi_x, dpi_y, is_multiframe, preview_rel_path,
                    proxy_rel_path, error_message
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(root_id, rel_path) DO UPDATE SET
                    abs_path_norm = excluded.abs_path_norm,
                    file_size = excluded.file_size,
                    mtime_ns = excluded.mtime_ns,
                    sha256_head = excluded.sha256_head,
                    status = excluded.status,
                    width = COALESCE(excluded.width, source_files.width),
                    height = COALESCE(excluded.height, source_files.height),
                    bit_depth = COALESCE(excluded.bit_depth, source_files.bit_depth),
                    channels = COALESCE(excluded.channels, source_files.channels),
                    has_ir_channel = CASE
                        WHEN excluded.status = 'active' THEN excluded.has_ir_channel
                        ELSE source_files.has_ir_channel
                    END,
                    icc_name = COALESCE(excluded.icc_name, source_files.icc_name),
                    icc_bytes = COALESCE(excluded.icc_bytes, source_files.icc_bytes),
                    scanner_make = COALESCE(excluded.scanner_make, source_files.scanner_make),
                    scanner_model = COALESCE(excluded.scanner_model, source_files.scanner_model),
                    scanner_software = COALESCE(excluded.scanner_software, source_files.scanner_software),
                    scan_datetime = COALESCE(excluded.scan_datetime, source_files.scan_datetime),
                    dpi_x = COALESCE(excluded.dpi_x, source_files.dpi_x),
                    dpi_y = COALESCE(excluded.dpi_y, source_files.dpi_y),
                    preview_rel_path = COALESCE(excluded.preview_rel_path, source_files.preview_rel_path),
                    proxy_rel_path = COALESCE(excluded.proxy_rel_path, source_files.proxy_rel_path),
                    error_message = excluded.error_message
                """,
                (
                    payload.root_id,
                    payload.rel_path,
                    payload.abs_path_norm,
                    payload.file_size,
                    payload.mtime_ns,
                    payload.sha256_head,
                    payload.status,
                    payload.width,
                    payload.height,
                    payload.bit_depth,
                    payload.channels,
                    1 if payload.has_ir_channel else 0,
                    payload.icc_name,
                    sqlite3.Binary(payload.icc_bytes)
                    if payload.icc_bytes is not None
                    else None,
                    payload.scanner_make,
                    payload.scanner_model,
                    payload.scanner_software,
                    payload.scan_datetime,
                    payload.dpi_x,
                    payload.dpi_y,
                    1 if payload.is_multiframe else 0,
                    payload.preview_rel_path,
                    payload.proxy_rel_path,
                    payload.error_message,
                ),
            )
            row = conn.execute(
                "SELECT id FROM source_files WHERE root_id = ? AND rel_path = ?",
                (payload.root_id, payload.rel_path),
            ).fetchone()
            if row is None:
                raise RuntimeError(
                    f"Failed to retrieve upserted source_file for {payload.rel_path}"
                )
            source_file_id = int(row["id"])

            if payload.status == "active":
                frame_count = conn.execute(
                    "SELECT COUNT(*) AS c FROM frames WHERE source_file_id = ?",
                    (source_file_id,),
                ).fetchone()["c"]
                if frame_count == 0:
                    conn.execute(
                        """
                        INSERT INTO frames (
                            source_file_id, frame_index, crop_x, crop_y, crop_w, crop_h,
                            deskew_deg, crop_confidence, rotation_deg, rotation_confidence,
                            is_bw, is_uninverted_neg, recipe_json, date_source,
                            date_ambiguous, date_confidence, needs_review,
                            review_reasons_json, status, updated_at
                        ) VALUES (
                            ?, 0, 0.0, 0.0, 1.0, 1.0,
                            0.0, 1.0, 0, 1.0,
                            0, 0, '{}', 'none',
                            0, 0.0, 0,
                            '[]', 'pending', ?
                        )
                        """,
                        (source_file_id, now),
                    )
            return source_file_id

    def mark_source_files_active(self, source_file_ids: Iterable[int]) -> int:
        """Restore previously offline source files to active without re-ingesting unchanged data."""
        ids = list(dict.fromkeys(int(sid) for sid in source_file_ids))
        if not ids:
            return 0
        total_updated = 0
        with self.connection() as conn:
            for chunk in _chunked(ids):
                placeholders = ",".join("?" for _ in chunk)
                cur = conn.execute(
                    f"UPDATE source_files SET status = 'active', error_message = NULL "
                    f"WHERE id IN ({placeholders}) AND status = 'offline'",
                    chunk,
                )
                total_updated += cur.rowcount
        return total_updated

    def mark_source_files_offline(self, root_id: int, rel_paths: Iterable[str]) -> int:
        """Mark missing files under an online root as offline while preserving frame edits."""
        paths = list(dict.fromkeys(rel_paths))
        if not paths:
            return 0
        total_updated = 0
        with self.connection() as conn:
            for chunk in _chunked(paths):
                placeholders = ",".join("?" for _ in chunk)
                cur = conn.execute(
                    f"UPDATE source_files SET status = 'offline' "
                    f"WHERE root_id = ? AND rel_path IN ({placeholders}) AND status != 'offline'",
                    [root_id, *chunk],
                )
                total_updated += cur.rowcount
        return total_updated

    def create_job(
        self,
        job_type: str,
        total_items: int = 0,
        message: str | None = None,
        *,
        status: str = "running",
    ) -> int:
        """Create a new background/CLI job record."""
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO jobs (job_type, status, total_items, completed_items, failed_items, message, started_at)
                VALUES (?, ?, ?, 0, 0, ?, ?)
                """,
                (job_type, status, total_items, message, utc_now_iso()),
            )
            if cur.lastrowid is None:
                raise RuntimeError("Failed to create job record")
            return int(cur.lastrowid)

    def update_job(
        self,
        job_id: int,
        *,
        status: str | None = None,
        total_items: int | None = None,
        completed_items: int | None = None,
        failed_items: int | None = None,
        message: str | None = None,
        only_active: bool = False,
    ) -> bool:
        """Incrementally update progress counters or message on an active job."""
        updates: list[str] = []
        params: list[Any] = []
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if total_items is not None:
            updates.append("total_items = ?")
            params.append(total_items)
        if completed_items is not None:
            updates.append("completed_items = ?")
            params.append(completed_items)
        if failed_items is not None:
            updates.append("failed_items = ?")
            params.append(failed_items)
        if message is not None:
            updates.append("message = ?")
            params.append(message)
        if not updates:
            return False
        params.append(job_id)
        where_clause = (
            "id = ? AND status IN ('queued', 'running')" if only_active else "id = ?"
        )
        with self.connection() as conn:
            cur = conn.execute(
                f"UPDATE jobs SET {', '.join(updates)} WHERE {where_clause}",
                params,
            )
            return cur.rowcount > 0

    def finish_job(
        self,
        job_id: int,
        *,
        status: str,
        completed_items: int,
        failed_items: int,
        message: str | None = None,
        only_active: bool = False,
    ) -> bool:
        """Update job completion totals and finish timestamp."""
        where_clause = (
            "id = ? AND status IN ('queued', 'running')" if only_active else "id = ?"
        )
        with self.connection() as conn:
            cur = conn.execute(
                f"""
                UPDATE jobs
                SET status = ?, completed_items = ?, failed_items = ?, message = ?, finished_at = ?
                WHERE {where_clause}
                """,
                (status, completed_items, failed_items, message, utc_now_iso(), job_id),
            )
            return cur.rowcount > 0

    def reconcile_interrupted_jobs(self) -> int:
        """Mark orphaned queued/running jobs and export runs from prior sessions as terminated."""
        now = utc_now_iso()
        with self.connection() as conn:
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = 'cancelled',
                    message = 'Interrupted by application restart',
                    finished_at = ?
                WHERE status IN ('queued', 'running')
                """,
                (now,),
            )
            conn.execute(
                """
                UPDATE export_runs
                SET status = 'failed',
                    finished_at = ?
                WHERE status IN ('queued', 'running')
                """,
                (now,),
            )
            return int(cur.rowcount or 0)

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        """Fetch a single job record as a dictionary."""
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row is not None else None

    def list_jobs(
        self, *, limit: int = 25, status: str | None = None
    ) -> list[dict[str, Any]]:
        """List recent jobs ordered newest first."""
        with self.connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM jobs ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def count_active_jobs(self) -> int:
        """Count all queued/running jobs across the full jobs table."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM jobs WHERE status IN ('queued', 'running')"
            ).fetchone()
        return int(row["c"] if row is not None else 0)

    def get_status_summary(self) -> dict[str, Any]:
        """Return aggregate counts of roots, source files, frames, and recent errors."""
        with self.connection() as conn:
            roots_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN is_online = 1 THEN 1 ELSE 0 END) AS online,
                    SUM(CASE WHEN is_online = 0 THEN 1 ELSE 0 END) AS offline
                FROM roots
                """
            ).fetchone()
            sources_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END) AS active,
                    SUM(CASE WHEN status = 'offline' THEN 1 ELSE 0 END) AS offline,
                    SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error
                FROM source_files
                """
            ).fetchone()
            frames_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending,
                    SUM(CASE WHEN status = 'approved' THEN 1 ELSE 0 END) AS approved,
                    SUM(CASE WHEN status = 'rejected' THEN 1 ELSE 0 END) AS rejected,
                    SUM(CASE WHEN needs_review = 1 THEN 1 ELSE 0 END) AS needs_review
                FROM frames
                """
            ).fetchone()
            error_rows = conn.execute(
                """
                SELECT abs_path_norm, error_message
                FROM source_files
                WHERE status = 'error'
                ORDER BY id DESC
                LIMIT 20
                """
            ).fetchall()

        return {
            "roots": {
                "total": int(roots_row["total"] or 0),
                "online": int(roots_row["online"] or 0),
                "offline": int(roots_row["offline"] or 0),
            },
            "source_files": {
                "total": int(sources_row["total"] or 0),
                "active": int(sources_row["active"] or 0),
                "offline": int(sources_row["offline"] or 0),
                "error": int(sources_row["error"] or 0),
            },
            "frames": {
                "total": int(frames_row["total"] or 0),
                "pending": int(frames_row["pending"] or 0),
                "approved": int(frames_row["approved"] or 0),
                "rejected": int(frames_row["rejected"] or 0),
                "needs_review": int(frames_row["needs_review"] or 0),
            },
            "errors": [
                {
                    "path": str(r["abs_path_norm"]),
                    "error": str(r["error_message"] or ""),
                }
                for r in error_rows
            ],
        }

    def set_setting(self, key: str, value: Any) -> None:
        """Persist a JSON setting value."""
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), utc_now_iso()),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Read a JSON setting value, returning default if absent or invalid."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT value_json FROM settings WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value_json"])
        except (TypeError, json.JSONDecodeError):
            return default

    def list_sources_for_geometry(
        self, *, recompute: bool = False
    ) -> list[sqlite3.Row]:
        """Return active source files needing geometry/state analysis."""
        with self.connection() as conn:
            if recompute:
                return conn.execute(
                    """
                    SELECT id, abs_path_norm, icc_bytes, proxy_rel_path, preview_rel_path,
                           width, height, scanner_make, scanner_model
                    FROM source_files
                    WHERE status = 'active'
                    ORDER BY id ASC
                    """
                ).fetchall()
            return conn.execute(
                """
                SELECT sf.id, sf.abs_path_norm, sf.icc_bytes, sf.proxy_rel_path, sf.preview_rel_path,
                       sf.width, sf.height, sf.scanner_make, sf.scanner_model
                FROM source_files sf
                WHERE sf.status = 'active'
                  AND sf.geometry_analyzed_at IS NULL
                ORDER BY sf.id ASC
                """
            ).fetchall()

    def get_frame_revisions_for_sources(
        self,
        source_file_ids: Iterable[int],
    ) -> dict[int, dict[int, int]]:
        """Return {source_file_id: {frame_id: revision}} snapshots for optimistic geometry writes."""
        ids = list(dict.fromkeys(int(sid) for sid in source_file_ids))
        result: dict[int, dict[int, int]] = {sid: {} for sid in ids}
        if not ids:
            return result
        with self.connection() as conn:
            for chunk in _chunked(ids):
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT id, source_file_id, revision FROM frames WHERE source_file_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                for r in rows:
                    result.setdefault(int(r["source_file_id"]), {})[int(r["id"])] = int(
                        r["revision"]
                    )
        return result

    def apply_geometry_analysis(
        self,
        source_file_id: int,
        *,
        is_multiframe: bool,
        frames: list[FrameAnalysisPayload],
        allow_overwrite_analyzed: bool = True,
        expected_frame_revisions: dict[int, int] | None = None,
    ) -> bool:
        """Persist 1:N frame geometry, state flags, and initial recipes if source/frames are unchanged."""
        if not frames:
            raise ValueError("apply_geometry_analysis requires at least one frame")
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                sf_row = conn.execute(
                    "SELECT status, geometry_analyzed_at FROM source_files WHERE id = ?",
                    (source_file_id,),
                ).fetchone()
                if sf_row is None or str(sf_row["status"]) != "active":
                    conn.rollback()
                    return False
                if (
                    not allow_overwrite_analyzed
                    and sf_row["geometry_analyzed_at"] is not None
                ):
                    conn.rollback()
                    return False
                if expected_frame_revisions is not None:
                    cur_rows = conn.execute(
                        "SELECT id, revision FROM frames WHERE source_file_id = ?",
                        (source_file_id,),
                    ).fetchall()
                    cur_map = {int(r["id"]): int(r["revision"]) for r in cur_rows}
                    if cur_map != expected_frame_revisions:
                        conn.rollback()
                        return False

                conn.execute(
                    "UPDATE source_files SET is_multiframe = ?, geometry_analyzed_at = ? WHERE id = ?",
                    (1 if is_multiframe else 0, now, source_file_id),
                )
                for frame in frames:
                    reasons_json = json.dumps(list(frame.review_reasons))
                    conn.execute(
                        """
                        INSERT INTO frames (
                            source_file_id, frame_index, crop_x, crop_y, crop_w, crop_h,
                            deskew_deg, crop_confidence, rotation_deg, rotation_confidence,
                            is_bw, is_uninverted_neg, recipe_json, date_source,
                            date_ambiguous, date_confidence, needs_review,
                            review_reasons_json, status, updated_at, revision
                        ) VALUES (
                            ?, ?, ?, ?, ?, ?,
                            ?, ?, 0, 1.0,
                            ?, ?, ?, 'none',
                            0, 0.0, ?,
                            ?, 'pending', ?, 0
                        )
                        ON CONFLICT(source_file_id, frame_index) DO UPDATE SET
                            crop_x = excluded.crop_x,
                            crop_y = excluded.crop_y,
                            crop_w = excluded.crop_w,
                            crop_h = excluded.crop_h,
                            deskew_deg = excluded.deskew_deg,
                            crop_confidence = excluded.crop_confidence,
                            is_bw = excluded.is_bw,
                            is_uninverted_neg = excluded.is_uninverted_neg,
                            recipe_json = excluded.recipe_json,
                            needs_review = excluded.needs_review,
                            review_reasons_json = excluded.review_reasons_json,
                            updated_at = excluded.updated_at,
                            revision = frames.revision + 1
                        """,
                        (
                            source_file_id,
                            frame.frame_index,
                            frame.crop_x,
                            frame.crop_y,
                            frame.crop_w,
                            frame.crop_h,
                            frame.deskew_deg,
                            frame.crop_confidence,
                            1 if frame.is_bw else 0,
                            1 if frame.is_uninverted_neg else 0,
                            frame.recipe_json,
                            1 if frame.needs_review else 0,
                            reasons_json,
                            now,
                        ),
                    )
                conn.execute(
                    "DELETE FROM frames WHERE source_file_id = ? AND frame_index >= ?",
                    (source_file_id, len(frames)),
                )
                conn.commit()
                return True
            except Exception:
                if conn.in_transaction:
                    conn.rollback()
                raise

    def get_frame_with_source(self, frame_id: int) -> sqlite3.Row | None:
        """Fetch a frame row joined with its parent source_file metadata."""
        with self.connection() as conn:
            return conn.execute(
                """
                SELECT f.*, sf.abs_path_norm, sf.icc_bytes, sf.icc_name,
                       sf.proxy_rel_path, sf.preview_rel_path, sf.is_multiframe,
                       sf.width AS source_width, sf.height AS source_height
                FROM frames f
                JOIN source_files sf ON sf.id = f.source_file_id
                WHERE f.id = ?
                """,
                (frame_id,),
            ).fetchone()

    @staticmethod
    def _escape_like(prefix: str) -> str:
        return prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    @staticmethod
    def _folder_of(rel_path: str) -> str:
        idx = rel_path.rfind("/")
        return rel_path[:idx] if idx >= 0 else ""

    @staticmethod
    def _serialize_frame_row(row: sqlite3.Row) -> dict[str, Any]:
        rel_path = str(row["rel_path"])
        folder = CatalogRepository._folder_of(rel_path)
        try:
            recipe = json.loads(row["recipe_json"] or "{}")
        except json.JSONDecodeError:
            recipe = {}
        try:
            review_reasons = json.loads(row["review_reasons_json"] or "[]")
        except json.JSONDecodeError:
            review_reasons = []

        return {
            "id": int(row["id"]),
            "source_file_id": int(row["source_file_id"]),
            "root_id": int(row["root_id"]),
            "rel_path": rel_path,
            "folder": folder,
            "filename": rel_path.rsplit("/", 1)[-1],
            "frame_index": int(row["frame_index"]),
            "frame_count": int(row["frame_count"])
            if "frame_count" in row.keys()
            else 1,
            "is_multiframe": bool(row["is_multiframe"]),
            "crop_x": float(row["crop_x"]),
            "crop_y": float(row["crop_y"]),
            "crop_w": float(row["crop_w"]),
            "crop_h": float(row["crop_h"]),
            "deskew_deg": float(row["deskew_deg"]),
            "crop_confidence": float(row["crop_confidence"]),
            "rotation_deg": int(row["rotation_deg"]),
            "rotation_confidence": float(row["rotation_confidence"]),
            "is_bw": bool(row["is_bw"]),
            "is_uninverted_neg": bool(row["is_uninverted_neg"]),
            "recipe": recipe,
            "date_raw_text": row["date_raw_text"],
            "date_iso": row["date_iso"],
            "date_source": str(row["date_source"]),
            "date_ambiguous": bool(row["date_ambiguous"]),
            "date_confidence": float(row["date_confidence"]),
            "needs_review": bool(row["needs_review"]),
            "review_reasons": review_reasons,
            "status": str(row["status"]),
            "vlm_notes": row["vlm_notes"],
            "updated_at": str(row["updated_at"]),
            "source_width": row["source_width"],
            "source_height": row["source_height"],
            "source_status": str(row["source_status"]),
        }

    def get_root(self, root_id: int) -> dict[str, Any] | None:
        """Fetch a single root record as a dictionary."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM roots WHERE id = ?", (root_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "path": str(row["path"]),
            "label": row["label"],
            "is_online": bool(row["is_online"]),
            "created_at": str(row["created_at"]),
            "last_scanned_at": row["last_scanned_at"],
        }

    def list_roots_with_stats(self) -> list[dict[str, Any]]:
        """List all roots with source/frame counts and folder breakdown."""
        with self.connection() as conn:
            root_rows = conn.execute(
                """
                SELECT r.*,
                       COUNT(DISTINCT sf.id) AS source_count,
                       COUNT(f.id) AS frame_count,
                       SUM(CASE WHEN f.needs_review = 1 THEN 1 ELSE 0 END) AS needs_review_count
                FROM roots r
                LEFT JOIN source_files sf ON sf.root_id = r.id
                LEFT JOIN frames f ON f.source_file_id = sf.id
                GROUP BY r.id
                ORDER BY r.id ASC
                """
            ).fetchall()
            folder_rows = conn.execute(
                """
                SELECT sf.root_id, sf.rel_path,
                       COUNT(f.id) AS frame_count,
                       SUM(CASE WHEN f.needs_review = 1 THEN 1 ELSE 0 END) AS needs_review_count
                FROM source_files sf
                JOIN frames f ON f.source_file_id = sf.id
                WHERE sf.status = 'active'
                GROUP BY sf.id
                ORDER BY sf.rel_path ASC
                """
            ).fetchall()

        folders_by_root: dict[int, dict[str, dict[str, Any]]] = {}
        for row in folder_rows:
            rid = int(row["root_id"])
            folder = self._folder_of(str(row["rel_path"]))
            bucket = folders_by_root.setdefault(rid, {}).setdefault(
                folder,
                {"folder": folder, "frame_count": 0, "needs_review_count": 0},
            )
            bucket["frame_count"] += int(row["frame_count"] or 0)
            bucket["needs_review_count"] += int(row["needs_review_count"] or 0)

        results: list[dict[str, Any]] = []
        for r in root_rows:
            rid = int(r["id"])
            folder_map = folders_by_root.get(rid, {})
            folders = sorted(folder_map.values(), key=lambda item: item["folder"])
            results.append(
                {
                    "id": rid,
                    "path": str(r["path"]),
                    "label": r["label"],
                    "is_online": bool(r["is_online"]),
                    "created_at": str(r["created_at"]),
                    "last_scanned_at": r["last_scanned_at"],
                    "source_count": int(r["source_count"] or 0),
                    "frame_count": int(r["frame_count"] or 0),
                    "needs_review_count": int(r["needs_review_count"] or 0),
                    "folders": folders,
                }
            )
        return results

    def _build_frame_where(
        self,
        *,
        root_id: int | None = None,
        folder: str | None = None,
        exact_folder: bool = False,
        status: str | None = None,
        needs_review: bool | None = None,
        is_bw: bool | None = None,
        is_uninverted_neg: bool | None = None,
        is_multiframe: bool | None = None,
        date_state: str | None = None,
        q: str | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = ["sf.status = 'active'"]
        params: list[Any] = []

        if root_id is not None:
            clauses.append("sf.root_id = ?")
            params.append(root_id)

        if folder is not None:
            clean_folder = folder.strip("/")
            if clean_folder in ("", "."):
                clauses.append("INSTR(sf.rel_path, '/') = 0")
            else:
                esc = self._escape_like(clean_folder)
                if exact_folder:
                    clauses.append(
                        "(sf.rel_path LIKE ? ESCAPE '\\' AND sf.rel_path NOT LIKE ? ESCAPE '\\')"
                    )
                    params.extend([f"{esc}/%", f"{esc}/%/%"])
                else:
                    clauses.append("sf.rel_path LIKE ? ESCAPE '\\'")
                    params.append(f"{esc}/%")

        if status is not None:
            clauses.append("f.status = ?")
            params.append(status)
        if needs_review is not None:
            clauses.append("f.needs_review = ?")
            params.append(1 if needs_review else 0)
        if is_bw is not None:
            clauses.append("f.is_bw = ?")
            params.append(1 if is_bw else 0)
        if is_uninverted_neg is not None:
            clauses.append("f.is_uninverted_neg = ?")
            params.append(1 if is_uninverted_neg else 0)
        if is_multiframe is not None:
            clauses.append("sf.is_multiframe = ?")
            params.append(1 if is_multiframe else 0)
        if date_state == "dated":
            clauses.append("(f.date_iso IS NOT NULL AND f.date_iso != '')")
        elif date_state == "undated":
            clauses.append("(f.date_iso IS NULL OR f.date_iso = '')")
        elif date_state == "ambiguous":
            clauses.append("f.date_ambiguous = 1")

        if q:
            like = f"%{self._escape_like(q.strip())}%"
            clauses.append(
                "(sf.rel_path LIKE ? ESCAPE '\\' OR COALESCE(f.date_raw_text, '') LIKE ? ESCAPE '\\' "
                "OR COALESCE(f.date_iso, '') LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like])

        return " AND ".join(clauses), params

    def get_filter_counts(
        self,
        *,
        root_id: int | None = None,
        folder: str | None = None,
        exact_folder: bool = False,
    ) -> dict[str, int]:
        """Compute smart-filter badge counts over active source frames."""
        where_sql, params = self._build_frame_where(
            root_id=root_id,
            folder=folder,
            exact_folder=exact_folder,
        )
        with self.connection() as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS all_count,
                    SUM(CASE WHEN f.needs_review = 1 THEN 1 ELSE 0 END) AS needs_review,
                    SUM(CASE WHEN sf.is_multiframe = 1 THEN 1 ELSE 0 END) AS multiframe,
                    SUM(CASE WHEN f.is_uninverted_neg = 1 THEN 1 ELSE 0 END) AS uninverted,
                    SUM(CASE WHEN f.is_bw = 1 THEN 1 ELSE 0 END) AS bw,
                    SUM(CASE WHEN f.date_iso IS NULL OR f.date_iso = '' THEN 1 ELSE 0 END) AS undated,
                    SUM(CASE WHEN f.date_ambiguous = 1 THEN 1 ELSE 0 END) AS ambiguous_dates,
                    SUM(CASE WHEN f.status = 'approved' THEN 1 ELSE 0 END) AS approved,
                    SUM(CASE WHEN f.status = 'rejected' THEN 1 ELSE 0 END) AS rejected,
                    SUM(CASE WHEN f.status = 'pending' THEN 1 ELSE 0 END) AS pending
                FROM frames f
                JOIN source_files sf ON sf.id = f.source_file_id
                WHERE {where_sql}
                """,
                params,
            ).fetchone()
        return {
            "all": int(row["all_count"] or 0),
            "needs_review": int(row["needs_review"] or 0),
            "multiframe": int(row["multiframe"] or 0),
            "uninverted": int(row["uninverted"] or 0),
            "bw": int(row["bw"] or 0),
            "undated": int(row["undated"] or 0),
            "ambiguous_dates": int(row["ambiguous_dates"] or 0),
            "approved": int(row["approved"] or 0),
            "rejected": int(row["rejected"] or 0),
            "pending": int(row["pending"] or 0),
        }

    def list_frames(
        self,
        *,
        root_id: int | None = None,
        folder: str | None = None,
        exact_folder: bool = False,
        status: str | None = None,
        needs_review: bool | None = None,
        is_bw: bool | None = None,
        is_uninverted_neg: bool | None = None,
        is_multiframe: bool | None = None,
        date_state: str | None = None,
        q: str | None = None,
        sort: str = "path",
        order: str = "asc",
        page: int = 1,
        per_page: int = 100,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated, filtered, sorted frame summaries and total count."""
        where_sql, params = self._build_frame_where(
            root_id=root_id,
            folder=folder,
            exact_folder=exact_folder,
            status=status,
            needs_review=needs_review,
            is_bw=is_bw,
            is_uninverted_neg=is_uninverted_neg,
            is_multiframe=is_multiframe,
            date_state=date_state,
            q=q,
        )
        direction = "DESC" if order.lower() == "desc" else "ASC"
        sort_map = {
            "path": f"sf.rel_path {direction}, f.frame_index ASC",
            "date": f"COALESCE(f.date_iso, '9999-99-99') {direction}, sf.rel_path ASC, f.frame_index ASC",
            "confidence": f"f.crop_confidence {direction}, sf.rel_path ASC, f.frame_index ASC",
            "id": f"f.id {direction}",
        }
        order_sql = sort_map.get(sort, sort_map["path"])
        safe_page = max(1, page)
        safe_per_page = max(1, min(500, per_page))
        offset = (safe_page - 1) * safe_per_page

        with self.connection() as conn:
            total_row = conn.execute(
                f"""
                SELECT COUNT(*) AS c
                FROM frames f
                JOIN source_files sf ON sf.id = f.source_file_id
                WHERE {where_sql}
                """,
                params,
            ).fetchone()
            total = int(total_row["c"] if total_row is not None else 0)

            rows = conn.execute(
                f"""
                SELECT f.*,
                       sf.root_id, sf.rel_path, sf.is_multiframe,
                       sf.width AS source_width, sf.height AS source_height,
                       sf.status AS source_status,
                       (SELECT COUNT(*) FROM frames f2 WHERE f2.source_file_id = f.source_file_id) AS frame_count
                FROM frames f
                JOIN source_files sf ON sf.id = f.source_file_id
                WHERE {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
                """,
                [*params, safe_per_page, offset],
            ).fetchall()

        return [self._serialize_frame_row(r) for r in rows], total

    def get_frame_detail(self, frame_id: int) -> dict[str, Any] | None:
        """Fetch full frame metadata, parent source metadata, and sibling frames."""
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT f.*,
                       sf.root_id, sf.rel_path, sf.abs_path_norm, sf.status AS source_status,
                       sf.width AS source_width, sf.height AS source_height,
                       sf.bit_depth, sf.channels, sf.has_ir_channel,
                       sf.icc_name, sf.scanner_make, sf.scanner_model, sf.scanner_software,
                       sf.scan_datetime, sf.dpi_x, sf.dpi_y, sf.is_multiframe,
                       (SELECT COUNT(*) FROM frames f2 WHERE f2.source_file_id = f.source_file_id) AS frame_count
                FROM frames f
                JOIN source_files sf ON sf.id = f.source_file_id
                WHERE f.id = ?
                """,
                (frame_id,),
            ).fetchone()
            if row is None:
                return None

            siblings = conn.execute(
                """
                SELECT f.*,
                       sf.root_id, sf.rel_path, sf.is_multiframe,
                       sf.width AS source_width, sf.height AS source_height,
                       sf.status AS source_status,
                       (SELECT COUNT(*) FROM frames f2 WHERE f2.source_file_id = f.source_file_id) AS frame_count
                FROM frames f
                JOIN source_files sf ON sf.id = f.source_file_id
                WHERE f.source_file_id = ?
                ORDER BY f.frame_index ASC
                """,
                (int(row["source_file_id"]),),
            ).fetchall()

        payload = self._serialize_frame_row(row)
        payload["source"] = {
            "id": int(row["source_file_id"]),
            "root_id": int(row["root_id"]),
            "rel_path": str(row["rel_path"]),
            "abs_path_norm": str(row["abs_path_norm"]),
            "status": str(row["source_status"]),
            "width": row["source_width"],
            "height": row["source_height"],
            "bit_depth": row["bit_depth"],
            "channels": row["channels"],
            "has_ir_channel": bool(row["has_ir_channel"]),
            "icc_name": row["icc_name"],
            "scanner_make": row["scanner_make"],
            "scanner_model": row["scanner_model"],
            "scanner_software": row["scanner_software"],
            "scan_datetime": row["scan_datetime"],
            "dpi_x": row["dpi_x"],
            "dpi_y": row["dpi_y"],
            "is_multiframe": bool(row["is_multiframe"]),
        }
        payload["siblings"] = [self._serialize_frame_row(s) for s in siblings]
        return payload

    def get_source_info(self, source_file_id: int) -> sqlite3.Row | None:
        """Fetch raw source_file row by ID."""
        with self.connection() as conn:
            return conn.execute(
                "SELECT * FROM source_files WHERE id = ?",
                (source_file_id,),
            ).fetchone()

    def update_frame(
        self, frame_id: int, updates: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Apply validated partial updates to a frame and return the updated detail."""
        if not updates:
            return self.get_frame_detail(frame_id)

        allowed_cols = {
            "crop_x",
            "crop_y",
            "crop_w",
            "crop_h",
            "deskew_deg",
            "crop_confidence",
            "rotation_deg",
            "is_bw",
            "is_uninverted_neg",
            "recipe_json",
            "date_raw_text",
            "date_iso",
            "date_source",
            "date_ambiguous",
            "needs_review",
            "review_reasons_json",
            "status",
        }
        set_parts: list[str] = []
        params: list[Any] = []
        for col, val in updates.items():
            if col not in allowed_cols:
                raise ValueError(f"Unsupported update field: {col}")
            set_parts.append(f"{col} = ?")
            params.append(val)

        set_parts.append("updated_at = ?")
        params.append(utc_now_iso())
        set_parts.append("revision = revision + 1")
        params.append(frame_id)

        with self.connection() as conn:
            cur = conn.execute(
                f"UPDATE frames SET {', '.join(set_parts)} WHERE id = ?",
                params,
            )
            if cur.rowcount == 0:
                return None
        return self.get_frame_detail(frame_id)

    def resolve_batch_frame_ids(
        self,
        *,
        frame_ids: list[int] | None = None,
        root_id: int | None = None,
        folder: str | None = None,
        exact_folder: bool = True,
    ) -> list[int]:
        """Resolve target frame IDs either explicitly or by root/folder scope."""
        if frame_ids is not None:
            clean_ids = list(dict.fromkeys(int(fid) for fid in frame_ids))
            if not clean_ids:
                return []
            matched: set[int] = set()
            with self.connection() as conn:
                for chunk in _chunked(clean_ids):
                    placeholders = ",".join("?" for _ in chunk)
                    rows = conn.execute(
                        f"SELECT id FROM frames WHERE id IN ({placeholders})",
                        chunk,
                    ).fetchall()
                    matched.update(int(r["id"]) for r in rows)
            return sorted(matched)

        if root_id is not None or folder is not None:
            where_sql, params = self._build_frame_where(
                root_id=root_id,
                folder=folder,
                exact_folder=exact_folder,
            )
            with self.connection() as conn:
                rows = conn.execute(
                    f"""
                    SELECT f.id
                    FROM frames f
                    JOIN source_files sf ON sf.id = f.source_file_id
                    WHERE {where_sql}
                    ORDER BY sf.rel_path ASC, f.frame_index ASC
                    """,
                    params,
                ).fetchall()
            return [int(r["id"]) for r in rows]

        return []

    def batch_update_frames(
        self,
        target_ids: list[int],
        *,
        status: str | None = None,
        clear_needs_review: bool = False,
        delta_rotation_deg: int | None = None,
        rotation_deg: int | None = None,
        recipe_json: str | None = None,
        date_iso: str | None = None,
        set_date: bool = False,
        date_source: str | None = None,
        date_ambiguous: bool | None = None,
        only_undated: bool = False,
    ) -> list[int]:
        """Apply a batch mutation transactionally across target frame IDs."""
        clean_target_ids = list(dict.fromkeys(int(fid) for fid in target_ids))
        if not clean_target_ids:
            return []

        now = utc_now_iso()
        set_parts: list[str] = ["updated_at = ?", "revision = revision + 1"]
        params: list[Any] = [now]
        extra_where = ""

        if status is not None:
            set_parts.append("status = ?")
            params.append(status)
        if clear_needs_review:
            set_parts.append("needs_review = 0")
            set_parts.append("review_reasons_json = '[]'")
        if rotation_deg is not None:
            set_parts.append("rotation_deg = ?")
            params.append(int(rotation_deg) % 360)
        elif delta_rotation_deg is not None:
            set_parts.append("rotation_deg = ((rotation_deg + ?) % 360 + 360) % 360")
            params.append(int(delta_rotation_deg))
        if recipe_json is not None:
            set_parts.append("recipe_json = ?")
            params.append(recipe_json)
        if set_date:
            set_parts.append("date_iso = ?")
            params.append(date_iso)
            if date_source is not None:
                set_parts.append("date_source = ?")
                params.append(date_source)
            if date_ambiguous is not None:
                set_parts.append("date_ambiguous = ?")
                params.append(1 if date_ambiguous else 0)
            if only_undated:
                extra_where = " AND (date_iso IS NULL OR date_iso = '')"

        affected_ids: list[int] = []
        with self.connection() as conn:
            for chunk in _chunked(clean_target_ids):
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT id FROM frames WHERE id IN ({placeholders}){extra_where}",
                    chunk,
                ).fetchall()
                chunk_affected = [int(r["id"]) for r in rows]
                if not chunk_affected:
                    continue
                aff_placeholders = ",".join("?" for _ in chunk_affected)
                conn.execute(
                    f"UPDATE frames SET {', '.join(set_parts)} WHERE id IN ({aff_placeholders})",
                    [*params, *chunk_affected],
                )
                affected_ids.extend(chunk_affected)
        return affected_ids

    def add_virtual_frame(
        self,
        source_file_id: int,
        *,
        crop_x: float,
        crop_y: float,
        crop_w: float,
        crop_h: float,
        deskew_deg: float = 0.0,
        rotation_deg: int = 0,
        is_bw: bool = False,
        is_uninverted_neg: bool = False,
        recipe_json: str | None = None,
    ) -> dict[str, Any]:
        """Append a new virtual frame box onto an existing source file."""
        from scansieve.imaging.pipeline import FrameRecipe

        effective_recipe = (
            recipe_json if recipe_json is not None else FrameRecipe().model_dump_json()
        )
        now = utc_now_iso()
        with self.connection() as conn:
            conn.execute(
                "UPDATE source_files SET geometry_analyzed_at = COALESCE(geometry_analyzed_at, ?) WHERE id = ?",
                (now, source_file_id),
            )
            row = conn.execute(
                "SELECT COALESCE(MAX(frame_index), -1) AS max_idx FROM frames WHERE source_file_id = ?",
                (source_file_id,),
            ).fetchone()
            next_idx = int(row["max_idx"]) + 1 if row is not None else 0
            cur = conn.execute(
                """
                INSERT INTO frames (
                    source_file_id, frame_index, crop_x, crop_y, crop_w, crop_h,
                    deskew_deg, crop_confidence, rotation_deg, rotation_confidence,
                    is_bw, is_uninverted_neg, recipe_json, date_source,
                    date_ambiguous, date_confidence, needs_review,
                    review_reasons_json, status, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, 1.0, ?, 1.0,
                    ?, ?, ?, 'none',
                    0, 0.0, 0,
                    '[]', 'pending', ?
                )
                """,
                (
                    source_file_id,
                    next_idx,
                    crop_x,
                    crop_y,
                    crop_w,
                    crop_h,
                    deskew_deg,
                    int(rotation_deg) % 360,
                    1 if is_bw else 0,
                    1 if is_uninverted_neg else 0,
                    effective_recipe,
                    now,
                ),
            )
            if cur.lastrowid is None:
                raise RuntimeError("Failed to insert virtual frame")
            new_id = int(cur.lastrowid)
            count_row = conn.execute(
                "SELECT COUNT(*) AS c FROM frames WHERE source_file_id = ?",
                (source_file_id,),
            ).fetchone()
            is_multi = 1 if (count_row is not None and int(count_row["c"]) >= 2) else 0
            conn.execute(
                "UPDATE source_files SET is_multiframe = ? WHERE id = ?",
                (is_multi, source_file_id),
            )
        detail = self.get_frame_detail(new_id)
        if detail is None:
            raise RuntimeError(f"Failed to load inserted virtual frame {new_id}")
        return detail

    def delete_virtual_frame(self, frame_id: int) -> tuple[int, list[dict[str, Any]]]:
        """Delete a virtual frame if siblings remain, renumber remaining indices cleanly."""
        with self.connection() as conn:
            target = conn.execute(
                "SELECT id, source_file_id FROM frames WHERE id = ?",
                (frame_id,),
            ).fetchone()
            if target is None:
                raise LookupError(f"Frame {frame_id} not found")
            source_file_id = int(target["source_file_id"])

            siblings = conn.execute(
                "SELECT id FROM frames WHERE source_file_id = ? ORDER BY frame_index ASC, id ASC",
                (source_file_id,),
            ).fetchall()
            if len(siblings) <= 1:
                raise ValueError(
                    "Cannot delete the sole remaining frame of a source scan"
                )

            conn.execute("DELETE FROM frames WHERE id = ?", (frame_id,))
            remaining = conn.execute(
                "SELECT id FROM frames WHERE source_file_id = ? ORDER BY frame_index ASC, id ASC",
                (source_file_id,),
            ).fetchall()

            # Renumber sequentially without colliding with UNIQUE(source_file_id, frame_index)
            now = utc_now_iso()
            for tmp_idx, r in enumerate(remaining, start=10000):
                conn.execute(
                    "UPDATE frames SET frame_index = ? WHERE id = ?",
                    (tmp_idx, int(r["id"])),
                )
            for new_idx, r in enumerate(remaining):
                conn.execute(
                    "UPDATE frames SET frame_index = ?, updated_at = ?, revision = revision + 1 WHERE id = ?",
                    (new_idx, now, int(r["id"])),
                )

            is_multi = 1 if len(remaining) >= 2 else 0
            conn.execute(
                "UPDATE source_files SET is_multiframe = ? WHERE id = ?",
                (is_multi, source_file_id),
            )

            updated_rows = conn.execute(
                """
                SELECT f.*,
                       sf.root_id, sf.rel_path, sf.is_multiframe,
                       sf.width AS source_width, sf.height AS source_height,
                       sf.status AS source_status,
                       (SELECT COUNT(*) FROM frames f2 WHERE f2.source_file_id = f.source_file_id) AS frame_count
                FROM frames f
                JOIN source_files sf ON sf.id = f.source_file_id
                WHERE f.source_file_id = ?
                ORDER BY f.frame_index ASC
                """,
                (source_file_id,),
            ).fetchall()
        return source_file_id, [self._serialize_frame_row(r) for r in updated_rows]

    def get_source_frame_ids(self, source_file_id: int) -> list[int]:
        """Return all frame IDs belonging to a source file."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT id FROM frames WHERE source_file_id = ? ORDER BY frame_index ASC",
                (source_file_id,),
            ).fetchall()
        return [int(r["id"]) for r in rows]

    def list_frames_for_vlm(self, *, reanalyze: bool = False) -> list[sqlite3.Row]:
        """Return active frames queued for VLM orientation and date-stamp analysis."""
        where_extra = "" if reanalyze else "AND f.vlm_analyzed_at IS NULL"
        with self.connection() as conn:
            return conn.execute(
                f"""
                SELECT f.*,
                       sf.root_id, sf.rel_path, sf.abs_path_norm, sf.icc_bytes,
                       sf.proxy_rel_path, sf.preview_rel_path, sf.is_multiframe
                FROM frames f
                JOIN source_files sf ON sf.id = f.source_file_id
                WHERE sf.status = 'active' {where_extra}
                ORDER BY sf.root_id ASC, sf.rel_path ASC, f.frame_index ASC
                """
            ).fetchall()

    def list_active_frames_in_folders(
        self,
        folder_keys: set[tuple[int, str]],
    ) -> list[sqlite3.Row]:
        """Return active frames belonging to the given (root_id, folder) roll buckets."""
        if not folder_keys:
            return []
        root_ids = sorted({rid for rid, _ in folder_keys})
        matched: list[sqlite3.Row] = []
        with self.connection() as conn:
            for chunk in _chunked(root_ids):
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"""
                    SELECT f.id, f.source_file_id, f.frame_index,
                           f.date_raw_text, f.date_iso, f.date_source,
                           f.date_ambiguous, f.date_confidence,
                           f.needs_review, f.review_reasons_json,
                           f.vlm_notes, f.vlm_analyzed_at, f.revision,
                           sf.root_id, sf.rel_path
                    FROM frames f
                    JOIN source_files sf ON sf.id = f.source_file_id
                    WHERE sf.status = 'active' AND sf.root_id IN ({placeholders})
                    ORDER BY sf.root_id ASC, sf.rel_path ASC, f.frame_index ASC
                    """,
                    chunk,
                ).fetchall()
                matched.extend(
                    r
                    for r in rows
                    if (int(r["root_id"]), self._folder_of(str(r["rel_path"])))
                    in folder_keys
                )
        matched.sort(
            key=lambda r: (int(r["root_id"]), str(r["rel_path"]), int(r["frame_index"]))
        )
        return matched

    def count_dated_and_review_frames(
        self, frame_ids: Iterable[int]
    ) -> tuple[int, int]:
        """Return (dated_count, needs_review_count) for the given frame IDs."""
        ids = list(dict.fromkeys(int(fid) for fid in frame_ids))
        if not ids:
            return 0, 0
        dated = 0
        needs_review = 0
        with self.connection() as conn:
            for chunk in _chunked(ids):
                placeholders = ",".join("?" for _ in chunk)
                row = conn.execute(
                    f"""
                    SELECT
                        SUM(CASE WHEN date_iso IS NOT NULL THEN 1 ELSE 0 END) AS dated_c,
                        SUM(CASE WHEN needs_review = 1 THEN 1 ELSE 0 END) AS review_c
                    FROM frames
                    WHERE id IN ({placeholders})
                    """,
                    chunk,
                ).fetchone()
                if row is not None:
                    dated += int(row["dated_c"] or 0)
                    needs_review += int(row["review_c"] or 0)
        return dated, needs_review

    def apply_vlm_frame_result(
        self,
        frame_id: int,
        *,
        rotation_deg: int,
        rotation_confidence: float,
        date_raw_text: str | None,
        date_iso: str | None,
        date_source: str,
        date_ambiguous: bool,
        date_confidence: float,
        needs_review: bool,
        review_reasons: list[str] | tuple[str, ...],
        vlm_notes: str | None,
        expected_revision: int | None = None,
        preserve_manual_date: bool = True,
    ) -> bool:
        """Persist VLM orientation, date OCR, and review metadata if frame revision is unchanged."""
        now = utc_now_iso()
        where_sql = "id = ?"
        where_params: list[Any] = [frame_id]
        if expected_revision is not None:
            where_sql += " AND revision = ?"
            where_params.append(expected_revision)

        if preserve_manual_date:
            sql = f"""
                UPDATE frames
                SET rotation_deg = ?,
                    rotation_confidence = ?,
                    date_raw_text = CASE WHEN date_source = 'manual' THEN date_raw_text ELSE ? END,
                    date_iso = CASE WHEN date_source = 'manual' THEN date_iso ELSE ? END,
                    date_source = CASE WHEN date_source = 'manual' THEN date_source ELSE ? END,
                    date_ambiguous = CASE WHEN date_source = 'manual' THEN date_ambiguous ELSE ? END,
                    date_confidence = CASE WHEN date_source = 'manual' THEN date_confidence ELSE ? END,
                    needs_review = ?,
                    review_reasons_json = ?,
                    vlm_notes = ?,
                    vlm_analyzed_at = ?,
                    updated_at = ?,
                    revision = revision + 1
                WHERE {where_sql}
                """
        else:
            sql = f"""
                UPDATE frames
                SET rotation_deg = ?,
                    rotation_confidence = ?,
                    date_raw_text = ?,
                    date_iso = ?,
                    date_source = ?,
                    date_ambiguous = ?,
                    date_confidence = ?,
                    needs_review = ?,
                    review_reasons_json = ?,
                    vlm_notes = ?,
                    vlm_analyzed_at = ?,
                    updated_at = ?,
                    revision = revision + 1
                WHERE {where_sql}
                """
        with self.connection() as conn:
            cur = conn.execute(
                sql,
                (
                    int(rotation_deg) % 360,
                    float(rotation_confidence),
                    date_raw_text,
                    date_iso,
                    date_source,
                    1 if date_ambiguous else 0,
                    float(date_confidence),
                    1 if needs_review else 0,
                    json.dumps(list(review_reasons)),
                    vlm_notes,
                    now,
                    now,
                    *where_params,
                ),
            )
            return cur.rowcount > 0

    def update_frame_roll_date(
        self,
        frame_id: int,
        *,
        date_iso: str | None,
        date_source: str,
        date_ambiguous: bool,
        needs_review: bool,
        review_reasons: list[str] | tuple[str, ...],
        vlm_notes: str | None = None,
        expected_revision: int | None = None,
    ) -> bool:
        """Update date disambiguation fields if frame is unchanged and not manually dated."""
        now = utc_now_iso()
        where_sql = "id = ? AND date_source != 'manual'"
        where_params: list[Any] = [frame_id]
        if expected_revision is not None:
            where_sql += " AND revision = ?"
            where_params.append(expected_revision)

        with self.connection() as conn:
            if vlm_notes is not None:
                cur = conn.execute(
                    f"""
                    UPDATE frames
                    SET date_iso = ?, date_source = ?, date_ambiguous = ?,
                        needs_review = ?, review_reasons_json = ?, vlm_notes = ?,
                        updated_at = ?, revision = revision + 1
                    WHERE {where_sql}
                    """,
                    (
                        date_iso,
                        date_source,
                        1 if date_ambiguous else 0,
                        1 if needs_review else 0,
                        json.dumps(list(review_reasons)),
                        vlm_notes,
                        now,
                        *where_params,
                    ),
                )
            else:
                cur = conn.execute(
                    f"""
                    UPDATE frames
                    SET date_iso = ?, date_source = ?, date_ambiguous = ?,
                        needs_review = ?, review_reasons_json = ?,
                        updated_at = ?, revision = revision + 1
                    WHERE {where_sql}
                    """,
                    (
                        date_iso,
                        date_source,
                        1 if date_ambiguous else 0,
                        1 if needs_review else 0,
                        json.dumps(list(review_reasons)),
                        now,
                        *where_params,
                    ),
                )
            return cur.rowcount > 0

    def _build_export_where(
        self,
        *,
        scope: str = "approved",
        frame_ids: list[int] | None = None,
        root_id: int | None = None,
        folder: str | None = None,
        online_only: bool = True,
    ) -> tuple[str, list[Any]] | None:
        clauses: list[str] = ["sf.status = 'active'"]
        clauses.append("r.is_online = 1" if online_only else "r.is_online = 0")
        params: list[Any] = []

        if scope == "approved":
            clauses.append("f.status = 'approved'")
        elif scope in ("non_rejected", "all"):
            clauses.append("f.status != 'rejected'")
        elif scope == "selection":
            clean_ids = [int(fid) for fid in (frame_ids or [])]
            if not clean_ids:
                return None
            placeholders = ",".join("?" for _ in clean_ids)
            clauses.append(f"f.id IN ({placeholders})")
            params.extend(clean_ids)
        else:
            raise ValueError(f"Unsupported export scope: {scope!r}")

        if root_id is not None:
            clauses.append("sf.root_id = ?")
            params.append(root_id)
        if folder is not None:
            clean_folder = folder.strip("/")
            if clean_folder in ("", "."):
                clauses.append("INSTR(sf.rel_path, '/') = 0")
            else:
                esc = self._escape_like(clean_folder)
                clauses.append("sf.rel_path LIKE ? ESCAPE '\\'")
                params.append(f"{esc}/%")

        return " AND ".join(clauses), params

    def count_offline_frames_for_export(
        self,
        *,
        scope: str = "approved",
        frame_ids: list[int] | None = None,
        root_id: int | None = None,
        folder: str | None = None,
    ) -> int:
        """Count matching frames whose parent source root is currently offline."""
        if scope == "selection":
            clean_ids = list(dict.fromkeys(int(fid) for fid in (frame_ids or [])))
            if not clean_ids:
                return 0
            total = 0
            with self.connection() as conn:
                for chunk in _chunked(clean_ids):
                    built = self._build_export_where(
                        scope=scope,
                        frame_ids=chunk,
                        root_id=root_id,
                        folder=folder,
                        online_only=False,
                    )
                    if built is None:
                        continue
                    where_sql, params = built
                    row = conn.execute(
                        f"""
                        SELECT COUNT(*) AS c
                        FROM frames f
                        JOIN source_files sf ON sf.id = f.source_file_id
                        JOIN roots r ON r.id = sf.root_id
                        WHERE {where_sql}
                        """,
                        params,
                    ).fetchone()
                    total += int(row["c"] if row is not None else 0)
            return total

        built = self._build_export_where(
            scope=scope,
            frame_ids=frame_ids,
            root_id=root_id,
            folder=folder,
            online_only=False,
        )
        if built is None:
            return 0
        where_sql, params = built
        with self.connection() as conn:
            row = conn.execute(
                f"""
                SELECT COUNT(*) AS c
                FROM frames f
                JOIN source_files sf ON sf.id = f.source_file_id
                JOIN roots r ON r.id = sf.root_id
                WHERE {where_sql}
                """,
                params,
            ).fetchone()
        return int(row["c"] if row is not None else 0)

    def list_frames_for_export(
        self,
        *,
        scope: str = "approved",
        frame_ids: list[int] | None = None,
        root_id: int | None = None,
        folder: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return active online frame + source records matching an export scope."""
        if scope == "selection":
            clean_ids = list(dict.fromkeys(int(fid) for fid in (frame_ids or [])))
            if not clean_ids:
                return []
            results: list[dict[str, Any]] = []
            with self.connection() as conn:
                for chunk in _chunked(clean_ids):
                    built = self._build_export_where(
                        scope=scope,
                        frame_ids=chunk,
                        root_id=root_id,
                        folder=folder,
                        online_only=True,
                    )
                    if built is None:
                        continue
                    where_sql, params = built
                    rows = conn.execute(
                        f"""
                        SELECT f.*,
                               sf.root_id, sf.rel_path, sf.abs_path_norm, sf.icc_bytes,
                               sf.scanner_make, sf.scanner_model, sf.scanner_software,
                               sf.scan_datetime, sf.dpi_x, sf.dpi_y, sf.is_multiframe,
                               r.label AS root_label,
                               (SELECT COUNT(*) FROM frames f2 WHERE f2.source_file_id = f.source_file_id) AS frame_count
                        FROM frames f
                        JOIN source_files sf ON sf.id = f.source_file_id
                        JOIN roots r ON r.id = sf.root_id
                        WHERE {where_sql}
                        """,
                        params,
                    ).fetchall()
                    results.extend(dict(r) for r in rows)
            results.sort(
                key=lambda r: (
                    int(r["root_id"]),
                    str(r["rel_path"]),
                    int(r["frame_index"]),
                    int(r["id"]),
                )
            )
            return results

        built = self._build_export_where(
            scope=scope,
            frame_ids=frame_ids,
            root_id=root_id,
            folder=folder,
            online_only=True,
        )
        if built is None:
            return []
        where_sql, params = built
        with self.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT f.*,
                       sf.root_id, sf.rel_path, sf.abs_path_norm, sf.icc_bytes,
                       sf.scanner_make, sf.scanner_model, sf.scanner_software,
                       sf.scan_datetime, sf.dpi_x, sf.dpi_y, sf.is_multiframe,
                       r.label AS root_label,
                       (SELECT COUNT(*) FROM frames f2 WHERE f2.source_file_id = f.source_file_id) AS frame_count
                FROM frames f
                JOIN source_files sf ON sf.id = f.source_file_id
                JOIN roots r ON r.id = sf.root_id
                WHERE {where_sql}
                ORDER BY sf.root_id ASC, sf.rel_path ASC, f.frame_index ASC, f.id ASC
                """,
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def create_export_run(
        self,
        *,
        destination_path: str,
        profile_json: str,
        planned_items: list[tuple[int, str | None, str | None]],
        status: str = "queued",
    ) -> int:
        """Create an export_runs record and its queued export_items rows transactionally."""
        now = utc_now_iso()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO export_runs (
                    destination_path, profile_json, status,
                    total_items, completed_items, failed_items, created_at
                ) VALUES (?, ?, ?, ?, 0, 0, ?)
                """,
                (destination_path, profile_json, status, len(planned_items), now),
            )
            if cur.lastrowid is None:
                raise RuntimeError("Failed to create export run record")
            run_id = int(cur.lastrowid)
            conn.executemany(
                """
                INSERT INTO export_items (
                    run_id, frame_id, master_path, viewing_path,
                    status, error_message, retry_count, updated_at
                ) VALUES (?, ?, ?, ?, 'queued', NULL, 0, ?)
                """,
                [
                    (run_id, fid, m_path, v_path, now)
                    for (fid, m_path, v_path) in planned_items
                ],
            )
        return run_id

    def update_export_run(
        self,
        run_id: int,
        *,
        status: str | None = None,
        completed_items: int | None = None,
        failed_items: int | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> None:
        """Update export_runs status, counts, or lifecycle timestamps."""
        updates: list[str] = []
        params: list[Any] = []
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if completed_items is not None:
            updates.append("completed_items = ?")
            params.append(completed_items)
        if failed_items is not None:
            updates.append("failed_items = ?")
            params.append(failed_items)
        if started_at is not None:
            updates.append("started_at = ?")
            params.append(started_at)
        if finished_at is not None:
            updates.append("finished_at = ?")
            params.append(finished_at)
        if not updates:
            return
        params.append(run_id)
        with self.connection() as conn:
            conn.execute(
                f"UPDATE export_runs SET {', '.join(updates)} WHERE id = ?",
                params,
            )

    def mark_export_item(
        self,
        item_id: int,
        *,
        status: str,
        error_message: str | None = None,
        master_path: str | None = None,
        viewing_path: str | None = None,
    ) -> None:
        """Persist completion or failure status (and optional committed paths) for one export item."""
        sets = ["status = ?", "error_message = ?", "updated_at = ?"]
        params: list[Any] = [status, error_message, utc_now_iso()]
        if master_path is not None:
            sets.append("master_path = ?")
            params.append(master_path)
        if viewing_path is not None:
            sets.append("viewing_path = ?")
            params.append(viewing_path)
        params.append(item_id)
        with self.connection() as conn:
            conn.execute(
                f"UPDATE export_items SET {', '.join(sets)} WHERE id = ?",
                params,
            )

    def prepare_export_retry(self, run_id: int) -> int:
        """Re-queue failed items in an export run, incrementing their retry_count."""
        now = utc_now_iso()
        with self.connection() as conn:
            run_row = conn.execute(
                "SELECT id FROM export_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if run_row is None:
                raise LookupError(f"Export run {run_id} not found")
            conn.execute(
                """
                UPDATE export_items
                SET status = 'queued',
                    retry_count = retry_count + 1,
                    error_message = NULL,
                    updated_at = ?
                WHERE run_id = ? AND status = 'failed'
                """,
                (now, run_id),
            )
            queued_row = conn.execute(
                "SELECT COUNT(*) AS c FROM export_items WHERE run_id = ? AND status = 'queued'",
                (run_id,),
            ).fetchone()
            return int(queued_row["c"] if queued_row is not None else 0)

    def count_export_items(self, run_id: int) -> int:
        """Return total number of export_items rows for a run without loading image blobs."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS c FROM export_items WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return int(row["c"] if row is not None else 0)

    def get_export_task_records(
        self,
        run_id: int,
        *,
        only_pending: bool = True,
    ) -> list[dict[str, Any]]:
        """Return export_items joined with frame & source metadata for execution."""
        status_clause = "AND ei.status IN ('queued', 'failed')" if only_pending else ""
        with self.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT ei.id AS export_item_id, ei.run_id, ei.frame_id,
                       ei.master_path, ei.viewing_path, ei.status AS export_status,
                       ei.retry_count,
                       f.frame_index, f.crop_x, f.crop_y, f.crop_w, f.crop_h,
                       f.deskew_deg, f.crop_confidence, f.rotation_deg,
                       f.is_bw, f.recipe_json, f.date_iso,
                       sf.rel_path, sf.abs_path_norm,
                       sf.width AS source_width, sf.height AS source_height,
                       sf.bit_depth, sf.channels,
                       sf.scanner_make, sf.scanner_model, sf.scanner_software,
                       sf.scan_datetime, sf.dpi_x, sf.dpi_y, sf.is_multiframe,
                       (SELECT COUNT(*) FROM frames f2 WHERE f2.source_file_id = f.source_file_id) AS frame_count
                FROM export_items ei
                JOIN frames f ON f.id = ei.frame_id
                JOIN source_files sf ON sf.id = f.source_file_id
                WHERE ei.run_id = ? {status_clause}
                ORDER BY ei.id ASC
                """,
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def sync_export_run_counts(
        self, run_id: int, *, finish: bool = False
    ) -> tuple[int, int, int, str]:
        """Recompute completed/failed counts from export_items and persist onto export_runs."""
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_count,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed_count
                FROM export_items
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
            total = int(row["total"] or 0) if row is not None else 0
            done_count = int(row["done_count"] or 0) if row is not None else 0
            failed_count = int(row["failed_count"] or 0) if row is not None else 0

            if finish:
                if failed_count == 0:
                    run_status = "completed"
                elif done_count > 0:
                    run_status = "partial"
                else:
                    run_status = "failed"
                conn.execute(
                    """
                    UPDATE export_runs
                    SET status = ?, completed_items = ?, failed_items = ?, finished_at = ?
                    WHERE id = ?
                    """,
                    (run_status, done_count, failed_count, utc_now_iso(), run_id),
                )
            else:
                run_status = "running"
                conn.execute(
                    """
                    UPDATE export_runs
                    SET completed_items = ?, failed_items = ?
                    WHERE id = ?
                    """,
                    (done_count, failed_count, run_id),
                )
        return total, done_count, failed_count, run_status

    def get_export_run(
        self,
        run_id: int,
        *,
        include_items: bool = False,
        item_status: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch an export_runs row, optionally with its export_items."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM export_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if row is None:
                return None
            result = dict(row)
            try:
                result["profile"] = json.loads(result["profile_json"])
            except (TypeError, json.JSONDecodeError):
                result["profile"] = {}

            if include_items:
                if item_status:
                    item_rows = conn.execute(
                        """
                        SELECT ei.*, sf.rel_path, f.frame_index, f.date_iso
                        FROM export_items ei
                        JOIN frames f ON f.id = ei.frame_id
                        JOIN source_files sf ON sf.id = f.source_file_id
                        WHERE ei.run_id = ? AND ei.status = ?
                        ORDER BY ei.id ASC
                        """,
                        (run_id, item_status),
                    ).fetchall()
                else:
                    item_rows = conn.execute(
                        """
                        SELECT ei.*, sf.rel_path, f.frame_index, f.date_iso
                        FROM export_items ei
                        JOIN frames f ON f.id = ei.frame_id
                        JOIN source_files sf ON sf.id = f.source_file_id
                        WHERE ei.run_id = ?
                        ORDER BY ei.id ASC
                        """,
                        (run_id,),
                    ).fetchall()
                result["items"] = [dict(r) for r in item_rows]
        return result

    def list_export_runs(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """List recent export runs newest first."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM export_runs ORDER BY id DESC LIMIT ?",
                (max(1, min(100, limit)),),
            ).fetchall()
        runs: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["profile"] = json.loads(item["profile_json"])
            except (TypeError, json.JSONDecodeError):
                item["profile"] = {}
            runs.append(item)
        return runs
