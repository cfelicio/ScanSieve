"""Roots, source_files, jobs, settings, and status summary queries for CatalogRepository."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from scansieve.db._repo_base import (
    SourceFileSnapshot,
    SourceIngestPayload,
    _chunked,
    _RepositoryBase,
    normalize_abs_path,
    utc_now_iso,
)


class _CatalogMixin(_RepositoryBase):
    """Repository methods for roots, source files, jobs, and persisted settings."""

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

    def get_source_info(self, source_file_id: int) -> sqlite3.Row | None:
        """Fetch raw source_file row by ID."""
        with self.connection() as conn:
            return conn.execute(
                "SELECT * FROM source_files WHERE id = ?",
                (source_file_id,),
            ).fetchone()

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
