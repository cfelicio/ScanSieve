"""Parallel, resumable export runner backed by ProcessPoolExecutor and SQLite export_runs."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scansieve.config import AppPaths, default_worker_count, get_app_paths
from scansieve.db.repository import CatalogRepository, utc_now_iso
from scansieve.export.metadata import FrameExportMetadata
from scansieve.export.profile import ExportProfile, plan_export_paths
from scansieve.export.writer import export_frame_files
from scansieve.imaging.geometry import FrameGeometry
from scansieve.imaging.pipeline import FrameRecipe


@dataclass(frozen=True, slots=True)
class ExportRunSummary:
    """Aggregate result from creating/executing or retrying an export run."""

    run_id: int
    destination_path: Path
    status: str
    total_items: int
    completed_items: int
    failed_items: int
    skipped_done: int
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class _ExportWorkerTask:
    export_item_id: int
    frame_id: int
    source_path: Path
    rel_path: str
    frame_index: int
    frame_count: int
    is_multiframe: bool
    crop_x: float
    crop_y: float
    crop_w: float
    crop_h: float
    deskew_deg: float
    crop_confidence: float
    rotation_deg: int
    is_bw: bool
    recipe_json: str
    date_iso: str | None
    scan_datetime: str | None
    scanner_make: str | None
    scanner_model: str | None
    scanner_software: str | None
    dpi_x: float | None
    dpi_y: float | None
    icc_bytes: bytes | None
    profile_json: str
    master_dest: Path | None
    viewing_dest: Path | None
    use_exiftool: bool


@dataclass(frozen=True, slots=True)
class _ExportWorkerResult:
    export_item_id: int
    frame_id: int
    success: bool
    error_message: str | None = None


def _export_frame_worker(task: _ExportWorkerTask) -> _ExportWorkerResult:
    """Picklable worker function executing 16-bit render + atomic export for one frame."""
    try:
        profile = ExportProfile.model_validate_json(task.profile_json)
        geom = FrameGeometry(
            frame_index=task.frame_index,
            crop_x=task.crop_x,
            crop_y=task.crop_y,
            crop_w=task.crop_w,
            crop_h=task.crop_h,
            deskew_deg=task.deskew_deg,
            crop_confidence=task.crop_confidence,
            rotation_deg=task.rotation_deg,
        )
        recipe = FrameRecipe.from_json_str(task.recipe_json)
        meta = FrameExportMetadata(
            date_iso=task.date_iso,
            scan_datetime=task.scan_datetime,
            scanner_make=task.scanner_make,
            scanner_model=task.scanner_model,
            scanner_software=task.scanner_software,
            source_rel_path=task.rel_path,
            frame_index=task.frame_index,
            frame_count=task.frame_count,
            is_multiframe=task.is_multiframe,
            dpi_x=task.dpi_x,
            dpi_y=task.dpi_y,
            record_source_provenance=profile.record_source_provenance,
        )
        export_frame_files(
            source_path=task.source_path,
            frame_geom=geom,
            recipe=recipe,
            is_bw=task.is_bw,
            profile=profile,
            meta=meta,
            master_dest=task.master_dest,
            viewing_dest=task.viewing_dest,
            icc_bytes_override=task.icc_bytes,
            use_exiftool=task.use_exiftool,
        )
        return _ExportWorkerResult(
            export_item_id=task.export_item_id,
            frame_id=task.frame_id,
            success=True,
        )
    except Exception as exc:
        return _ExportWorkerResult(
            export_item_id=task.export_item_id,
            frame_id=task.frame_id,
            success=False,
            error_message=f"{type(exc).__name__}: {exc}",
        )


def _build_worker_tasks(
    rows: list[dict[str, Any]],
    *,
    profile_json: str,
    use_exiftool: bool,
) -> list[_ExportWorkerTask]:
    tasks: list[_ExportWorkerTask] = []
    for r in rows:
        icc_raw = r["icc_bytes"]
        tasks.append(
            _ExportWorkerTask(
                export_item_id=int(r["export_item_id"]),
                frame_id=int(r["frame_id"]),
                source_path=Path(str(r["abs_path_norm"])),
                rel_path=str(r["rel_path"]),
                frame_index=int(r["frame_index"]),
                frame_count=int(r.get("frame_count") or 1),
                is_multiframe=bool(r["is_multiframe"]),
                crop_x=float(r["crop_x"]),
                crop_y=float(r["crop_y"]),
                crop_w=float(r["crop_w"]),
                crop_h=float(r["crop_h"]),
                deskew_deg=float(r["deskew_deg"]),
                crop_confidence=float(r["crop_confidence"]),
                rotation_deg=int(r["rotation_deg"]),
                is_bw=bool(r["is_bw"]),
                recipe_json=str(r["recipe_json"] or "{}"),
                date_iso=str(r["date_iso"]) if r["date_iso"] else None,
                scan_datetime=str(r["scan_datetime"]) if r["scan_datetime"] else None,
                scanner_make=str(r["scanner_make"]) if r["scanner_make"] else None,
                scanner_model=str(r["scanner_model"]) if r["scanner_model"] else None,
                scanner_software=str(r["scanner_software"]) if r["scanner_software"] else None,
                dpi_x=float(r["dpi_x"]) if r["dpi_x"] is not None else None,
                dpi_y=float(r["dpi_y"]) if r["dpi_y"] is not None else None,
                icc_bytes=bytes(icc_raw) if icc_raw is not None else None,
                profile_json=profile_json,
                master_dest=Path(str(r["master_path"])) if r["master_path"] else None,
                viewing_dest=Path(str(r["viewing_path"])) if r["viewing_path"] else None,
                use_exiftool=use_exiftool,
            )
        )
    return tasks


def preview_export_paths(
    repo: CatalogRepository,
    destination_dir: Path | str,
    profile: ExportProfile,
    *,
    frame_ids: list[int] | None = None,
    root_id: int | None = None,
    folder: str | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Preview sample output paths and frame count without writing any files."""
    dest = Path(destination_dir).expanduser().resolve()
    frames = repo.list_frames_for_export(
        scope=profile.scope,
        frame_ids=frame_ids,
        root_id=root_id,
        folder=folder,
    )
    planned = plan_export_paths(dest, profile, frames)
    samples: list[dict[str, Any]] = []
    for rec, plan in zip(frames[:limit], planned[:limit], strict=True):
        samples.append(
            {
                "frame_id": plan.frame_id,
                "rel_path": str(rec["rel_path"]),
                "frame_index": int(rec["frame_index"]),
                "date_iso": rec.get("date_iso"),
                "master_rel_path": plan.master_rel,
                "viewing_rel_path": plan.viewing_rel,
            }
        )
    return {
        "destination_path": str(dest),
        "total_frames": len(frames),
        "samples": samples,
    }


def create_export_run_record(
    *,
    repo: CatalogRepository,
    destination_dir: Path | str,
    profile: ExportProfile,
    frame_ids: list[int] | None = None,
    root_id: int | None = None,
    folder: str | None = None,
) -> int:
    """Resolve target frames + collision-safe paths and persist an export_runs row."""
    dest = Path(destination_dir).expanduser().resolve()
    frames = repo.list_frames_for_export(
        scope=profile.scope,
        frame_ids=frame_ids,
        root_id=root_id,
        folder=folder,
    )
    if not frames:
        raise ValueError(f"No active frames match export scope {profile.scope!r}")

    planned = plan_export_paths(dest, profile, frames)
    planned_tuples = [
        (
            p.frame_id,
            str(p.master_path) if p.master_path is not None else None,
            str(p.viewing_path) if p.viewing_path is not None else None,
        )
        for p in planned
    ]
    return repo.create_export_run(
        destination_path=str(dest),
        profile_json=profile.model_dump_json(),
        planned_items=planned_tuples,
        status="queued",
    )


def execute_export_run(
    run_id: int,
    *,
    paths: AppPaths | None = None,
    workers: int | None = None,
    job_id: int | None = None,
    use_exiftool: bool = True,
) -> ExportRunSummary:
    """Execute all queued/failed items for an existing export run in parallel."""
    t0 = time.perf_counter()
    app_paths = paths or get_app_paths()
    repo = CatalogRepository(app_paths.db_path)

    run = repo.get_export_run(run_id)
    if run is None:
        raise LookupError(f"Export run {run_id} not found")

    dest = Path(str(run["destination_path"]))
    dest.mkdir(parents=True, exist_ok=True)
    profile_json = str(run["profile_json"])

    pending_rows = repo.get_export_task_records(run_id, only_pending=True)
    all_rows = repo.get_export_task_records(run_id, only_pending=False)
    skipped_done = max(0, len(all_rows) - len(pending_rows))

    if job_id is None:
        job_id = repo.create_job(
            "export",
            total_items=len(pending_rows),
            message=f"Exporting {len(pending_rows)} frame(s) to {dest}",
        )
    else:
        repo.update_job(
            job_id,
            status="running",
            total_items=len(pending_rows),
            completed_items=0,
            failed_items=0,
            message=f"Exporting {len(pending_rows)} frame(s) to {dest}",
        )

    repo.update_export_run(
        run_id,
        status="running",
        started_at=run.get("started_at") or utc_now_iso(),
    )

    if not pending_rows:
        total, done_count, failed_count, run_status = repo.sync_export_run_counts(
            run_id, finish=True
        )
        msg = f"Export run #{run_id} already complete ({done_count}/{total} done)"
        repo.finish_job(
            job_id,
            status="completed",
            completed_items=0,
            failed_items=0,
            message=msg,
        )
        return ExportRunSummary(
            run_id=run_id,
            destination_path=dest,
            status=run_status,
            total_items=total,
            completed_items=done_count,
            failed_items=failed_count,
            skipped_done=skipped_done,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    tasks = _build_worker_tasks(
        pending_rows,
        profile_json=profile_json,
        use_exiftool=use_exiftool,
    )
    resolved_workers = max(1, workers if workers is not None else default_worker_count())
    resolved_workers = min(resolved_workers, len(tasks))

    batch_done = 0
    batch_failed = 0

    def _record_result(res: _ExportWorkerResult) -> None:
        nonlocal batch_done, batch_failed
        if res.success:
            repo.mark_export_item(res.export_item_id, status="done", error_message=None)
            batch_done += 1
        else:
            repo.mark_export_item(
                res.export_item_id,
                status="failed",
                error_message=res.error_message or "Unknown export error",
            )
            batch_failed += 1
        repo.sync_export_run_counts(run_id, finish=False)
        repo.update_job(
            job_id,
            completed_items=batch_done,
            failed_items=batch_failed,
            message=f"Exported {batch_done}/{len(tasks)} (failed: {batch_failed})",
        )

    if resolved_workers == 1 or os.environ.get("SCANSIEVE_EXPORT_INPROCESS") == "1":
        for task in tasks:
            _record_result(_export_frame_worker(task))
    else:
        with ProcessPoolExecutor(max_workers=resolved_workers) as pool:
            futures = [pool.submit(_export_frame_worker, t) for t in tasks]
            for fut in as_completed(futures):
                _record_result(fut.result())

    total, done_count, failed_count, run_status = repo.sync_export_run_counts(
        run_id, finish=True
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary_msg = (
        f"Export run #{run_id} {run_status}: {done_count}/{total} exported, "
        f"{failed_count} failed ({elapsed_ms:.0f} ms)"
    )
    job_status = "completed" if failed_count == 0 or done_count > 0 else "failed"
    repo.finish_job(
        job_id,
        status=job_status,
        completed_items=batch_done,
        failed_items=batch_failed,
        message=summary_msg,
    )

    return ExportRunSummary(
        run_id=run_id,
        destination_path=dest,
        status=run_status,
        total_items=total,
        completed_items=done_count,
        failed_items=failed_count,
        skipped_done=skipped_done,
        elapsed_ms=elapsed_ms,
    )


def run_export(
    destination_dir: Path | str,
    profile: ExportProfile,
    *,
    paths: AppPaths | None = None,
    frame_ids: list[int] | None = None,
    root_id: int | None = None,
    folder: str | None = None,
    workers: int | None = None,
    job_id: int | None = None,
    use_exiftool: bool = True,
) -> ExportRunSummary:
    """Create and execute a new parallel export run."""
    app_paths = paths or get_app_paths()
    repo = CatalogRepository(app_paths.db_path)
    run_id = create_export_run_record(
        repo=repo,
        destination_dir=destination_dir,
        profile=profile,
        frame_ids=frame_ids,
        root_id=root_id,
        folder=folder,
    )
    return execute_export_run(
        run_id,
        paths=app_paths,
        workers=workers,
        job_id=job_id,
        use_exiftool=use_exiftool,
    )


def retry_export_run(
    run_id: int,
    *,
    paths: AppPaths | None = None,
    workers: int | None = None,
    job_id: int | None = None,
    use_exiftool: bool = True,
) -> ExportRunSummary:
    """Retry only failed/queued items in an existing export run without re-exporting done items."""
    app_paths = paths or get_app_paths()
    repo = CatalogRepository(app_paths.db_path)
    repo.prepare_export_retry(run_id)
    return execute_export_run(
        run_id,
        paths=app_paths,
        workers=workers,
        job_id=job_id,
        use_exiftool=use_exiftool,
    )
