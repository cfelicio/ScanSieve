"""Non-destructive parallel root scanner and preview ingestion."""

from __future__ import annotations

import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from scansieve.config import AppPaths, SUPPORTED_EXTENSIONS, default_worker_count, get_app_paths
from scansieve.db.repository import (
    CatalogRepository,
    SourceIngestPayload,
    normalize_abs_path,
)
from scansieve.imaging.color import generate_previews
from scansieve.imaging.loader import load_full_image


@dataclass(frozen=True, slots=True)
class ScanSummary:
    """Result metrics for a single root scan operation."""

    root_id: int
    root_path: Path
    root_online: bool
    total_discovered: int
    ingested: int
    skipped_unchanged: int
    restored_online: int
    marked_offline: int
    errors: int
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class _IngestTask:
    root_id: int
    rel_path: str
    abs_path: Path
    abs_path_norm: str
    file_size: int
    mtime_ns: int
    sha256_head: str
    data_dir: Path
    preview_rel_path: str
    proxy_rel_path: str


def compute_sha256_head(path: Path, num_bytes: int = 65536) -> str:
    """Compute SHA-256 hex digest of the first 64 KiB of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        chunk = fh.read(num_bytes)
        if chunk:
            hasher.update(chunk)
    return hasher.hexdigest()


def _preview_rel_paths(root_id: int, rel_path: str) -> tuple[str, str]:
    key = hashlib.sha256(f"{root_id}:{rel_path}".encode("utf-8")).hexdigest()[:16]
    return f"previews/{key}.jpg", f"previews/proxy/{key}.tif"


def _ingest_single_file_worker(task: _IngestTask) -> SourceIngestPayload:
    """Decode full-res image, extract metadata, and generate sRGB + 16-bit proxy assets."""
    try:
        arr, meta = load_full_image(task.abs_path)
        preview_abs = task.data_dir / task.preview_rel_path
        proxy_abs = task.data_dir / task.proxy_rel_path
        generate_previews(arr, meta.icc_bytes, preview_abs, proxy_abs)
        return SourceIngestPayload(
            root_id=task.root_id,
            rel_path=task.rel_path,
            abs_path_norm=task.abs_path_norm,
            file_size=task.file_size,
            mtime_ns=task.mtime_ns,
            sha256_head=task.sha256_head,
            status="active",
            width=meta.width,
            height=meta.height,
            bit_depth=meta.bit_depth,
            channels=meta.channels,
            has_ir_channel=meta.has_ir_channel,
            icc_name=meta.icc_name,
            icc_bytes=meta.icc_bytes,
            scanner_make=meta.scanner_make,
            scanner_model=meta.scanner_model,
            scanner_software=meta.scanner_software,
            scan_datetime=meta.scan_datetime,
            dpi_x=meta.dpi_x,
            dpi_y=meta.dpi_y,
            is_multiframe=False,
            preview_rel_path=task.preview_rel_path,
            proxy_rel_path=task.proxy_rel_path,
            error_message=None,
        )
    except Exception as exc:
        return SourceIngestPayload(
            root_id=task.root_id,
            rel_path=task.rel_path,
            abs_path_norm=task.abs_path_norm,
            file_size=task.file_size,
            mtime_ns=task.mtime_ns,
            sha256_head=task.sha256_head,
            status="error",
            error_message=f"{type(exc).__name__}: {exc}",
        )


def _is_root_accessible(root_path: Path) -> bool:
    try:
        if not root_path.exists() or not root_path.is_dir():
            return False
        # Verify directory listing actually works (catches unmounted/stale drive handles).
        with os.scandir(root_path) as it:
            next(it, None)
        return True
    except OSError:
        return False


def _discover_scan_files(root_path: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames.sort()
        filenames.sort()
        base = Path(dirpath)
        for name in filenames:
            if name.startswith("._"):
                continue
            file_path = base / name
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            rel = file_path.relative_to(root_path).as_posix()
            found.append((rel, file_path))
    return found


def scan_root(
    root_folder: Path | str,
    *,
    paths: AppPaths | None = None,
    workers: int | None = None,
    job_id: int | None = None,
) -> ScanSummary:
    """Non-destructively scan a folder into the SQLite catalog and generate previews."""
    t0 = time.perf_counter()
    app_paths = paths or get_app_paths()
    app_paths.ensure_dirs()
    repo = CatalogRepository(app_paths.db_path)

    root_path = Path(root_folder).resolve()
    if not _is_root_accessible(root_path):
        existing_root = repo.get_root_by_path(root_path)
        if existing_root is None:
            if job_id is not None:
                repo.finish_job(
                    job_id,
                    status="failed",
                    completed_items=0,
                    failed_items=1,
                    message=f"Scan root directory not accessible: {root_path}",
                )
            raise FileNotFoundError(f"Scan root directory not accessible: {root_path}")
        root_id = int(existing_root["id"])
        repo.mark_root_online(root_id, is_online=False, scanned=False)
        if job_id is not None:
            repo.finish_job(
                job_id,
                status="completed",
                completed_items=0,
                failed_items=0,
                message=f"Root offline: {root_path}",
            )
        return ScanSummary(
            root_id=root_id,
            root_path=root_path,
            root_online=False,
            total_discovered=0,
            ingested=0,
            skipped_unchanged=0,
            restored_online=0,
            marked_offline=0,
            errors=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    root_id = repo.upsert_root(root_path)
    existing = repo.get_source_snapshots_for_root(root_id)
    discovered = _discover_scan_files(root_path)

    worker_count = workers if workers is not None and workers >= 1 else default_worker_count()
    if job_id is None:
        job_id = repo.create_job(
            "scan",
            total_items=len(discovered),
            message=f"Scanning {root_path}",
        )
    else:
        repo.update_job(
            job_id,
            status="running",
            total_items=len(discovered),
            message=f"Scanning {root_path}",
        )

    seen_rel_paths: set[str] = set()
    tasks: list[_IngestTask] = []
    skipped_unchanged = 0
    restore_ids: list[int] = []

    for rel_path, abs_path in discovered:
        seen_rel_paths.add(rel_path)
        try:
            stat = abs_path.stat()
            file_size = int(stat.st_size)
            mtime_ns = int(stat.st_mtime_ns)
            sha_head = compute_sha256_head(abs_path)
        except OSError as exc:
            repo.upsert_source_and_ensure_frame(
                SourceIngestPayload(
                    root_id=root_id,
                    rel_path=rel_path,
                    abs_path_norm=normalize_abs_path(abs_path),
                    file_size=0,
                    mtime_ns=0,
                    sha256_head="",
                    status="error",
                    error_message=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        snap = existing.get(rel_path)
        if snap is not None and snap.file_size == file_size and snap.mtime_ns == mtime_ns and snap.sha256_head == sha_head:
            has_previews = (
                snap.preview_rel_path is not None
                and snap.proxy_rel_path is not None
                and (app_paths.data_dir / snap.preview_rel_path).is_file()
                and (app_paths.data_dir / snap.proxy_rel_path).is_file()
            )
            if snap.status == "active" and has_previews:
                skipped_unchanged += 1
                continue
            if snap.status == "offline" and has_previews:
                restore_ids.append(snap.id)
                skipped_unchanged += 1
                continue

        preview_rel, proxy_rel = _preview_rel_paths(root_id, rel_path)
        tasks.append(
            _IngestTask(
                root_id=root_id,
                rel_path=rel_path,
                abs_path=abs_path,
                abs_path_norm=normalize_abs_path(abs_path),
                file_size=file_size,
                mtime_ns=mtime_ns,
                sha256_head=sha_head,
                data_dir=app_paths.data_dir,
                preview_rel_path=preview_rel,
                proxy_rel_path=proxy_rel,
            )
        )

    restored_online = repo.mark_source_files_active(restore_ids)

    payloads: list[SourceIngestPayload] = []
    if tasks:
        if len(tasks) > 1 and worker_count > 1:
            actual_workers = min(worker_count, len(tasks))
            with ProcessPoolExecutor(max_workers=actual_workers) as pool:
                payloads = list(pool.map(_ingest_single_file_worker, tasks))
        else:
            payloads = [_ingest_single_file_worker(t) for t in tasks]

    ingested = 0
    errors = 0
    for payload in payloads:
        repo.upsert_source_and_ensure_frame(payload)
        if payload.status == "active":
            ingested += 1
        else:
            errors += 1

    missing_rel_paths = [
        rel for rel, snap in existing.items() if rel not in seen_rel_paths and snap.status != "offline"
    ]
    marked_offline = repo.mark_source_files_offline(root_id, missing_rel_paths)
    repo.mark_root_online(root_id, is_online=True, scanned=True)

    repo.finish_job(
        job_id,
        status="completed",
        completed_items=skipped_unchanged + ingested,
        failed_items=errors,
        message=f"Scanned {len(discovered)} files ({ingested} ingested, {skipped_unchanged} unchanged)",
    )

    return ScanSummary(
        root_id=root_id,
        root_path=root_path,
        root_online=True,
        total_discovered=len(discovered),
        ingested=ingested,
        skipped_unchanged=skipped_unchanged,
        restored_online=restored_online,
        marked_offline=marked_offline,
        errors=errors,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
