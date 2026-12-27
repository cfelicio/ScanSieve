"""Shared repository types, chunking helpers, and SQLite connection base class."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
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


class _RepositoryBase:
    """Base SQLite connection and serialization helpers shared by repository mixins."""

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
        folder = _RepositoryBase._folder_of(rel_path)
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
