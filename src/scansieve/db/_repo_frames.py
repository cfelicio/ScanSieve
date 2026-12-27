"""Frame query, edit, batch mutation, and virtual box methods for CatalogRepository."""

from __future__ import annotations

import sqlite3
from typing import Any

from scansieve.db._repo_base import (
    _chunked,
    _RepositoryBase,
    utc_now_iso,
)


class _FramesMixin(_RepositoryBase):
    """Repository methods for querying, updating, batch-editing, and managing virtual frames."""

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
