"""Non-destructive parallel root scanner and preview ingestion."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from scansieve.config import (
    AppPaths,
    SUPPORTED_EXTENSIONS,
    cap_workers_for_memory,
    default_worker_count,
    estimate_image_worker_bytes,
    get_app_paths,
)
from scansieve.db.repository import (
    CatalogRepository,
    SourceIngestPayload,
    normalize_abs_path,
)
from scansieve.imaging.color import generate_previews
from scansieve.imaging.loader import load_full_image
from scansieve.web.cache import invalidate_thumbnails


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hours, rem_m = divmod(mins, 60)
    return f"{hours}h {rem_m:02d}m"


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


def _discover_scan_files(
    root_path: Path,
    *,
    on_progress: Callable[[int, str], None] | None = None,
) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    last_cb = 0.0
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
        if on_progress is not None:
            now_m = time.monotonic()
            if now_m - last_cb >= 0.4:
                last_cb = now_m
                rel_dir = base.relative_to(root_path).as_posix()
                on_progress(len(found), "." if rel_dir == "." else rel_dir)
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

    if job_id is None:
        job_id = repo.create_job(
            "scan",
            total_items=0,
            message=f"Discovering files in {root_path}...",
        )
    else:
        repo.update_job(
            job_id,
            status="running",
            total_items=0,
            message=f"Discovering files in {root_path}...",
        )

    def _on_discover_progress(found_count: int, rel_dir: str) -> None:
        repo.update_job(
            job_id,
            status="running",
            total_items=found_count,
            message=f"Discovering files... {found_count} found ({rel_dir})",
        )

    discovered = _discover_scan_files(root_path, on_progress=_on_discover_progress)

    worker_count = (
        workers if workers is not None and workers >= 1 else default_worker_count()
    )
    repo.update_job(
        job_id,
        status="running",
        total_items=len(discovered),
        message=f"Found {len(discovered)} files in {root_path}; checking changes...",
    )

    seen_rel_paths: set[str] = set()
    tasks: list[_IngestTask] = []
    skipped_unchanged = 0
    discovery_errors = 0
    ingest_errors = 0
    first_error: str | None = None
    restore_ids: list[int] = []
    ingested = 0
    errors = 0
    total_discovered = len(discovered)

    try:
        check_t0 = time.monotonic()
        last_ui_update = 0.0
        for idx, (rel_path, abs_path) in enumerate(discovered, start=1):
            seen_rel_paths.add(rel_path)
            try:
                stat = abs_path.stat()
                file_size = int(stat.st_size)
                mtime_ns = int(stat.st_mtime_ns)
                sha_head = compute_sha256_head(abs_path)
            except OSError as exc:
                discovery_errors += 1
                err_msg = f"{type(exc).__name__}: {exc}"
                if first_error is None:
                    first_error = f"{rel_path}: {err_msg}"
                repo.upsert_source_and_ensure_frame(
                    SourceIngestPayload(
                        root_id=root_id,
                        rel_path=rel_path,
                        abs_path_norm=normalize_abs_path(abs_path),
                        file_size=0,
                        mtime_ns=0,
                        sha256_head="",
                        status="error",
                        error_message=err_msg,
                    )
                )
                continue

            snap = existing.get(rel_path)
            if (
                snap is not None
                and snap.file_size == file_size
                and snap.mtime_ns == mtime_ns
                and snap.sha256_head == sha_head
            ):
                has_previews = (
                    snap.preview_rel_path is not None
                    and snap.proxy_rel_path is not None
                    and (app_paths.data_dir / snap.preview_rel_path).is_file()
                    and (app_paths.data_dir / snap.proxy_rel_path).is_file()
                )
                if snap.status == "active" and has_previews:
                    skipped_unchanged += 1
                    now_m = time.monotonic()
                    if now_m - last_ui_update >= 0.4:
                        last_ui_update = now_m
                        elapsed = max(0.001, now_m - check_t0)
                        eta = _format_eta((total_discovered - idx) / (idx / elapsed))
                        repo.update_job(
                            job_id,
                            completed_items=skipped_unchanged,
                            failed_items=discovery_errors,
                            message=f"Checking files {idx}/{total_discovered} ({skipped_unchanged} unchanged, ETA ~{eta}) - {rel_path}",
                        )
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
            now_m = time.monotonic()
            if now_m - last_ui_update >= 0.4:
                last_ui_update = now_m
                elapsed = max(0.001, now_m - check_t0)
                eta = _format_eta((total_discovered - idx) / (idx / elapsed))
                repo.update_job(
                    job_id,
                    completed_items=skipped_unchanged,
                    failed_items=discovery_errors,
                    message=f"Checking files {idx}/{total_discovered} ({len(tasks)} to ingest, ETA ~{eta}) - {rel_path}",
                )

        restored_online = repo.mark_source_files_active(restore_ids)

        if tasks:
            total_tasks = len(tasks)
            ingest_t0 = time.monotonic()
            last_ui_update = 0.0
            processed_tasks = 0
            repo.update_job(
                job_id,
                completed_items=skipped_unchanged,
                failed_items=discovery_errors,
                message=f"Building previews 0/{total_tasks} ({worker_count} workers)...",
            )

            def _record_payload(payload: SourceIngestPayload) -> None:
                nonlocal \
                    ingested, \
                    ingest_errors, \
                    first_error, \
                    processed_tasks, \
                    last_ui_update
                source_file_id = repo.upsert_source_and_ensure_frame(payload)
                if payload.status == "active":
                    invalidate_thumbnails(
                        app_paths, repo.get_source_frame_ids(source_file_id)
                    )
                processed_tasks += 1
                if payload.status == "active":
                    ingested += 1
                else:
                    ingest_errors += 1
                    if first_error is None and payload.error_message:
                        first_error = f"{payload.rel_path}: {payload.error_message}"

                now_m = time.monotonic()
                if processed_tasks == total_tasks or (now_m - last_ui_update) >= 0.4:
                    last_ui_update = now_m
                    elapsed = max(0.001, now_m - ingest_t0)
                    rate = processed_tasks / elapsed
                    remaining = max(0, total_tasks - processed_tasks)
                    eta_str = _format_eta(remaining / rate) if rate > 0 else "-"
                    repo.update_job(
                        job_id,
                        completed_items=skipped_unchanged + ingested,
                        failed_items=discovery_errors + ingest_errors,
                        message=(
                            f"Building previews {processed_tasks}/{total_tasks} "
                            f"({rate:.1f}/s, ETA ~{eta_str}) - {payload.rel_path}"
                        ),
                    )

            if total_tasks > 1 and worker_count > 1:
                est_bytes = max(
                    estimate_image_worker_bytes(
                        2000, 1500, bit_depth=16, channels=3, stage="scan"
                    ),
                    *(int(t.file_size) * 5 for t in tasks),
                )
                actual_workers = cap_workers_for_memory(
                    min(worker_count, total_tasks), est_bytes
                )
                if actual_workers <= 1:
                    for t in tasks:
                        _record_payload(_ingest_single_file_worker(t))
                else:
                    # Submit at most actual_workers * 2 futures at a time to bound peak memory.
                    with ProcessPoolExecutor(max_workers=actual_workers) as pool:
                        it = iter(tasks)
                        in_flight = set()
                        for _ in range(min(total_tasks, actual_workers * 2)):
                            in_flight.add(
                                pool.submit(_ingest_single_file_worker, next(it))
                            )
                        while in_flight:
                            done, in_flight = wait(
                                in_flight, return_when=FIRST_COMPLETED
                            )
                            for fut in done:
                                _record_payload(fut.result())
                                nxt = next(it, None)
                                if nxt is not None:
                                    in_flight.add(
                                        pool.submit(_ingest_single_file_worker, nxt)
                                    )
            else:
                for t in tasks:
                    _record_payload(_ingest_single_file_worker(t))

        errors = discovery_errors + ingest_errors

        missing_rel_paths = [
            rel
            for rel, snap in existing.items()
            if rel not in seen_rel_paths and snap.status != "offline"
        ]
        marked_offline = repo.mark_source_files_offline(root_id, missing_rel_paths)
        repo.mark_root_online(root_id, is_online=True, scanned=True)
    except BaseException as exc:
        repo.finish_job(
            job_id,
            status="failed",
            completed_items=skipped_unchanged + ingested,
            failed_items=max(discovery_errors + ingest_errors, 1),
            message=f"Scan aborted: {type(exc).__name__}: {exc}",
        )
        raise

    completed_total = skipped_unchanged + ingested
    job_status = (
        "failed"
        if (len(discovered) > 0 and completed_total == 0 and errors > 0)
        else "completed"
    )
    err_suffix = f", {errors} error(s)" if errors > 0 else ""
    if first_error and errors > 0:
        err_suffix += f": {first_error}"
    repo.finish_job(
        job_id,
        status=job_status,
        completed_items=completed_total,
        failed_items=errors,
        message=f"Scanned {len(discovered)} files ({ingested} ingested, {skipped_unchanged} unchanged{err_suffix})",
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
