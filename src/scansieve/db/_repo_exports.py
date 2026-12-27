"""Export scope selection, export_runs ledger, and retry queries for CatalogRepository."""

from __future__ import annotations

import json
from typing import Any

from scansieve.db._repo_base import _chunked, _RepositoryBase, utc_now_iso


class _ExportsMixin(_RepositoryBase):
    """Repository methods for export frame selection and export run/item tracking."""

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
