"""Geometry analysis, VLM orientation/date persistence, and roll-date queries for CatalogRepository."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from typing import Any

from scansieve.db._repo_base import (
    FrameAnalysisPayload,
    _RepositoryBase,
    _chunked,
    utc_now_iso,
)


class _AnalysisMixin(_RepositoryBase):
    """Repository methods for background geometry analysis and VLM/roll date writes."""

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
