"""SQLite catalog repository facade composing catalog, frame, and export domain mixins."""

from __future__ import annotations

from scansieve.db._repo_base import (
    _SQLITE_IN_CHUNK_SIZE,
    FrameAnalysisPayload,
    SourceFileSnapshot,
    SourceIngestPayload,
    _chunked,
    normalize_abs_path,
    utc_now_iso,
)
from scansieve.db._repo_analysis import _AnalysisMixin
from scansieve.db._repo_catalog import _CatalogMixin
from scansieve.db._repo_exports import _ExportsMixin
from scansieve.db._repo_frames import _FramesMixin

__all__ = [
    "CatalogRepository",
    "FrameAnalysisPayload",
    "SourceFileSnapshot",
    "SourceIngestPayload",
    "_SQLITE_IN_CHUNK_SIZE",
    "_chunked",
    "normalize_abs_path",
    "utc_now_iso",
]


class CatalogRepository(_CatalogMixin, _FramesMixin, _AnalysisMixin, _ExportsMixin):
    """Transactional data access layer over the ScanSieve SQLite catalog."""
