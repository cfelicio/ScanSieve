"""Parallel, resumable export runner backed by ProcessPoolExecutor and SQLite export_runs."""

from __future__ import annotations

import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scansieve.config import (
    AppPaths,
    cap_workers_for_memory,
    default_worker_count,
    estimate_image_worker_bytes,
    get_app_paths,
)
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
    skipped_offline_count: int = 0
    warning_message: str | None = None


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
    profile_json: str
    master_dest: Path | None
    viewing_dest: Path | None
    use_exiftool: bool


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
class _ExportWorkerResult:
    export_item_id: int
    frame_id: int
    success: bool
    error_message: str | None = None
    master_path: str | None = None
    viewing_path: str | None = None
    rel_path: str = ""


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
        write_res = export_frame_files(
            source_path=task.source_path,
            frame_geom=geom,
            recipe=recipe,
            is_bw=task.is_bw,
            profile=profile,
            meta=meta,
            master_dest=task.master_dest,
            viewing_dest=task.viewing_dest,
            use_exiftool=task.use_exiftool,
        )
        return _ExportWorkerResult(
            export_item_id=task.export_item_id,
            frame_id=task.frame_id,
            success=True,
            master_path=str(write_res.master_path) if write_res.master_path is not None else None,
            viewing_path=str(write_res.viewing_path) if write_res.viewing_path is not None else None,
            rel_path=task.rel_path,
        )
    except Exception as exc:
        return _ExportWorkerResult(
            export_item_id=task.export_item_id,
            frame_id=task.frame_id,
            success=False,
            error_message=f"{type(exc).__name__}: {exc}",
            rel_path=task.rel_path,
        )


def _build_worker_tasks(
    rows: list[dict[str, Any]],
    *,
    profile_json: str,
    use_exiftool: bool,
) -> list[_ExportWorkerTask]:
    tasks: list[_ExportWorkerTask] = []
    for r in rows:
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
    skipped_offline = repo.count_offline_frames_for_export(
        scope=profile.scope,
        frame_ids=frame_ids,
        root_id=root_id,
        folder=folder,
    )
    sample_frames = frames[:limit]
    planned = plan_export_paths(dest, profile, sample_frames)
    samples: list[dict[str, Any]] = []
    for rec, plan in zip(sample_frames, planned, strict=True):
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
    warning = (
        f"Skipped {skipped_offline} frame(s) from offline source folder(s)."
        if skipped_offline > 0
        else None
    )
    return {
        "destination_path": str(dest),
        "total_frames": len(frames),
        "skipped_offline_count": skipped_offline,
        "warning": warning,
        "samples": samples,
    }


def create_export_run_with_stats(
    *,
    repo: CatalogRepository,
    destination_dir: Path | str,
    profile: ExportProfile,
    frame_ids: list[int] | None = None,
    root_id: int | None = None,
    folder: str | None = None,
) -> tuple[int, int]:
    """Resolve online target frames + collision-safe paths and persist an export_runs row."""
    dest = Path(destination_dir).expanduser().resolve()
    frames = repo.list_frames_for_export(
        scope=profile.scope,
        frame_ids=frame_ids,
        root_id=root_id,
        folder=folder,
    )
    skipped_offline = repo.count_offline_frames_for_export(
        scope=profile.scope,
        frame_ids=frame_ids,
        root_id=root_id,
        folder=folder,
    )
    if not frames:
        if skipped_offline > 0:
            raise ValueError(
                f"Cannot export: matching source folder(s) are offline ({skipped_offline} frame(s) skipped)."
            )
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
    run_id = repo.create_export_run(
        destination_path=str(dest),
        profile_json=profile.model_dump_json(),
        planned_items=planned_tuples,
        status="queued",
    )
    return run_id, skipped_offline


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
    run_id, _ = create_export_run_with_stats(
        repo=repo,
        destination_dir=destination_dir,
        profile=profile,
        frame_ids=frame_ids,
        root_id=root_id,
        folder=folder,
    )
    return run_id


def execute_export_run(
    run_id: int,
    *,
    paths: AppPaths | None = None,
    workers: int | None = None,
    job_id: int | None = None,
    use_exiftool: bool = True,
    skipped_offline_count: int = 0,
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
    total_run_items = repo.count_export_items(run_id)
    skipped_done = max(0, total_run_items - len(pending_rows))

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
    max_task_bytes = max(
        (
            estimate_image_worker_bytes(
                r.get("source_width"),
                r.get("source_height"),
                bit_depth=r.get("bit_depth"),
                channels=r.get("channels"),
                stage="export",
            )
            for r in pending_rows
        ),
        default=estimate_image_worker_bytes(2000, 1500, stage="export"),
    )
    resolved_workers = max(1, workers if workers is not None else default_worker_count())
    resolved_workers = cap_workers_for_memory(min(resolved_workers, len(tasks)), max_task_bytes)

    batch_done = 0
    batch_failed = 0
    export_t0 = time.monotonic()
    last_ui_update = 0.0
    total_tasks = len(tasks)

    def _record_result(res: _ExportWorkerResult) -> None:
        nonlocal batch_done, batch_failed, last_ui_update
        if res.success:
            repo.mark_export_item(
                res.export_item_id,
                status="done",
                error_message=None,
                master_path=res.master_path,
                viewing_path=res.viewing_path,
            )
            batch_done += 1
        else:
            repo.mark_export_item(
                res.export_item_id,
                status="failed",
                error_message=res.error_message or "Unknown export error",
            )
            batch_failed += 1
        processed = batch_done + batch_failed
        now_m = time.monotonic()
        if processed == total_tasks or (now_m - last_ui_update) >= 0.4:
            last_ui_update = now_m
            repo.sync_export_run_counts(run_id, finish=False)
            elapsed = max(0.001, now_m - export_t0)
            rate = processed / elapsed
            remaining = max(0, total_tasks - processed)
            eta_str = _format_eta(remaining / rate) if rate > 0 else "-"
            fail_suffix = f", failed: {batch_failed}" if batch_failed > 0 else ""
            name_suffix = f" - {res.rel_path}" if res.rel_path else ""
            repo.update_job(
                job_id,
                completed_items=batch_done,
                failed_items=batch_failed,
                message=(
                    f"Exporting {processed}/{total_tasks} "
                    f"({rate:.1f}/s, ETA ~{eta_str}{fail_suffix}){name_suffix}"
                ),
            )

    try:
        if resolved_workers == 1 or os.environ.get("SCANSIEVE_EXPORT_INPROCESS") == "1":
            for task in tasks:
                _record_result(_export_frame_worker(task))
        else:
            with ProcessPoolExecutor(max_workers=resolved_workers) as pool:
                it = iter(tasks)
                in_flight = set()
                for _ in range(min(total_tasks, resolved_workers * 2)):
                    in_flight.add(pool.submit(_export_frame_worker, next(it)))
                while in_flight:
                    done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for fut in done:
                        _record_result(fut.result())
                        nxt = next(it, None)
                        if nxt is not None:
                            in_flight.add(pool.submit(_export_frame_worker, nxt))
    except BaseException as exc:
        repo.update_export_run(run_id, status="failed")
        repo.finish_job(
            job_id,
            status="failed",
            completed_items=batch_done,
            failed_items=max(batch_failed, 1),
            message=f"Export run #{run_id} aborted: {type(exc).__name__}: {exc}",
        )
        raise

    total, done_count, failed_count, run_status = repo.sync_export_run_counts(
        run_id, finish=True
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    warning_msg = (
        f"Skipped {skipped_offline_count} frame(s) from offline source folder(s)."
        if skipped_offline_count > 0
        else None
    )
    offline_suffix = f"; skipped {skipped_offline_count} offline" if skipped_offline_count > 0 else ""
    summary_msg = (
        f"Export run #{run_id} {run_status}: {done_count}/{total} exported, "
        f"{failed_count} failed{offline_suffix} ({elapsed_ms:.0f} ms)"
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
        skipped_offline_count=skipped_offline_count,
        warning_message=warning_msg,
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
    run_id, skipped_offline = create_export_run_with_stats(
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
        skipped_offline_count=skipped_offline,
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
