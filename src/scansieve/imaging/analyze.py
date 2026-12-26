"""Parallel catalog geometry and image-state analysis runner."""

from __future__ import annotations

import logging
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

from scansieve.config import (
    AppPaths,
    cap_workers_for_memory,
    default_worker_count,
    estimate_image_worker_bytes,
    format_duration_short,
    get_app_paths,
)
from scansieve.db.repository import CatalogRepository, FrameAnalysisPayload
from scansieve.imaging.color import load_proxy_image
from scansieve.imaging.detect import detect_image_state
from scansieve.imaging.geometry import analyze_image_geometry
from scansieve.imaging.loader import load_full_image
from scansieve.imaging.pipeline import FrameRecipe
from scansieve.web.cache import invalidate_thumbnails

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GeometrySummary:
    """Aggregate statistics from running geometry + state analysis."""

    total_sources: int
    analyzed: int
    skipped: int
    multiframe_sources: int
    total_frames_written: int
    bw_frames: int
    uninverted_frames: int
    needs_review_frames: int
    errors: int
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class _GeometryTask:
    source_file_id: int
    abs_path: Path
    proxy_abs: Path | None
    icc_bytes: bytes | None
    force_split: bool


@dataclass(frozen=True, slots=True)
class _GeometryWorkerResult:
    source_file_id: int
    is_multiframe: bool
    frames: list[FrameAnalysisPayload]
    error_message: str | None = None


def _analyze_source_worker(task: _GeometryTask) -> _GeometryWorkerResult:
    """Run geometry + state detection on a single source scan using 16-bit proxy when present."""
    try:
        if task.proxy_abs is not None and task.proxy_abs.is_file():
            arr = load_proxy_image(task.proxy_abs)
        else:
            arr, _ = load_full_image(task.abs_path)

        geom_res = analyze_image_geometry(arr, force_split=task.force_split)
        frame_payloads: list[FrameAnalysisPayload] = []
        for frame_geom in geom_res.frames:
            state = detect_image_state(arr, frame_geom, icc_bytes=task.icc_bytes)
            recipe = FrameRecipe(invert_negative=state.is_uninverted_neg)
            reasons = tuple(
                dict.fromkeys([*frame_geom.review_reasons, *state.review_reasons])
            )
            needs_review = frame_geom.needs_review or bool(reasons)
            frame_payloads.append(
                FrameAnalysisPayload(
                    frame_index=frame_geom.frame_index,
                    crop_x=frame_geom.crop_x,
                    crop_y=frame_geom.crop_y,
                    crop_w=frame_geom.crop_w,
                    crop_h=frame_geom.crop_h,
                    deskew_deg=frame_geom.deskew_deg,
                    crop_confidence=frame_geom.crop_confidence,
                    is_bw=state.is_bw,
                    is_uninverted_neg=state.is_uninverted_neg,
                    recipe_json=recipe.model_dump_json(),
                    needs_review=needs_review,
                    review_reasons=reasons,
                )
            )
        return _GeometryWorkerResult(
            source_file_id=task.source_file_id,
            is_multiframe=geom_res.is_multiframe,
            frames=frame_payloads,
        )
    except Exception as exc:
        return _GeometryWorkerResult(
            source_file_id=task.source_file_id,
            is_multiframe=False,
            frames=[],
            error_message=f"{type(exc).__name__}: {exc}",
        )


def analyze_catalog_geometry(
    *,
    paths: AppPaths | None = None,
    workers: int | None = None,
    recompute: bool = False,
    force_split: bool = False,
    job_id: int | None = None,
) -> GeometrySummary:
    """Analyze geometry, multi-frame splits, B&W, and uninverted negatives across catalog."""
    t0 = time.perf_counter()
    app_paths = paths or get_app_paths()
    repo = CatalogRepository(app_paths.db_path)

    status_summary = repo.get_status_summary()
    total_active = int(status_summary["source_files"]["active"])
    rows = repo.list_sources_for_geometry(recompute=recompute)
    revisions_by_source = repo.get_frame_revisions_for_sources(
        [int(r["id"]) for r in rows]
    )
    skipped = max(0, total_active - len(rows))

    if job_id is None:
        job_id = repo.create_job(
            "analyze_geometry",
            total_items=len(rows),
            message=f"Analyzing geometry for {len(rows)} active source files",
        )
    else:
        repo.update_job(
            job_id,
            status="running",
            total_items=len(rows),
            message=f"Analyzing geometry for {len(rows)} active source files",
        )

    tasks: list[_GeometryTask] = []
    max_task_bytes = 0
    for row in rows:
        proxy_rel = row["proxy_rel_path"]
        proxy_abs = (app_paths.data_dir / proxy_rel) if proxy_rel else None
        has_proxy = proxy_abs is not None and proxy_abs.is_file()
        icc_raw = row["icc_bytes"]
        if has_proxy:
            est_b = estimate_image_worker_bytes(
                1200, 1200, bit_depth=16, channels=3, stage="geometry"
            )
        else:
            est_b = estimate_image_worker_bytes(
                row["width"], row["height"], bit_depth=16, channels=3, stage="geometry"
            )
        if est_b > max_task_bytes:
            max_task_bytes = est_b
        tasks.append(
            _GeometryTask(
                source_file_id=int(row["id"]),
                abs_path=Path(str(row["abs_path_norm"])),
                proxy_abs=proxy_abs if has_proxy else None,
                icc_bytes=bytes(icc_raw) if icc_raw is not None else None,
                force_split=force_split,
            )
        )

    worker_count = (
        workers if workers is not None and workers >= 1 else default_worker_count()
    )
    path_by_id = {int(row["id"]): str(row["abs_path_norm"]) for row in rows}
    analyzed = 0
    multiframe_sources = 0
    total_frames_written = 0
    bw_frames = 0
    uninverted_frames = 0
    needs_review_frames = 0
    errors = 0
    first_error: str | None = None

    try:
        if tasks:
            total_tasks = len(tasks)
            geom_t0 = time.monotonic()
            last_ui_update = 0.0
            processed = 0

            def _record_geom(res: _GeometryWorkerResult) -> None:
                nonlocal analyzed, skipped, multiframe_sources, total_frames_written
                nonlocal bw_frames, uninverted_frames, needs_review_frames
                nonlocal errors, first_error, processed, last_ui_update
                processed += 1
                src_label = path_by_id.get(
                    res.source_file_id, f"source#{res.source_file_id}"
                )
                if res.error_message is not None:
                    errors += 1
                    err_entry = f"{src_label}: {res.error_message}"
                    logger.warning("Geometry analysis failed for %s", err_entry)
                    if first_error is None:
                        first_error = err_entry
                else:
                    applied = repo.apply_geometry_analysis(
                        res.source_file_id,
                        is_multiframe=res.is_multiframe,
                        frames=res.frames,
                        allow_overwrite_analyzed=recompute,
                        expected_frame_revisions=revisions_by_source.get(
                            res.source_file_id, {}
                        ),
                    )
                    if not applied:
                        skipped += 1
                        logger.info(
                            "Skipped stale geometry write for %s (modified mid-job)",
                            src_label,
                        )
                    else:
                        old_ids = set(
                            revisions_by_source.get(res.source_file_id, {}).keys()
                        )
                        new_ids = set(repo.get_source_frame_ids(res.source_file_id))
                        removed_ids = list(old_ids - new_ids)
                        if removed_ids:
                            invalidate_thumbnails(
                                app_paths, removed_ids, evict_state=True
                            )
                        if new_ids:
                            invalidate_thumbnails(app_paths, list(new_ids))
                        analyzed += 1
                        if res.is_multiframe:
                            multiframe_sources += 1
                        total_frames_written += len(res.frames)
                        for fr in res.frames:
                            if fr.is_bw:
                                bw_frames += 1
                            if fr.is_uninverted_neg:
                                uninverted_frames += 1
                            if fr.needs_review:
                                needs_review_frames += 1

                now_m = time.monotonic()
                if processed == total_tasks or (now_m - last_ui_update) >= 0.4:
                    last_ui_update = now_m
                    elapsed = max(0.001, now_m - geom_t0)
                    rate = processed / elapsed
                    remaining = max(0, total_tasks - processed)
                    eta_str = (
                        format_duration_short(remaining / rate) if rate > 0 else "-"
                    )
                    short_name = Path(src_label).name
                    repo.update_job(
                        job_id,
                        completed_items=analyzed,
                        failed_items=errors,
                        message=(
                            f"Analyzing geometry {processed}/{total_tasks} "
                            f"({rate:.1f}/s, ETA ~{eta_str}) - {short_name}"
                        ),
                    )

            if total_tasks > 1 and worker_count > 1:
                actual_workers = cap_workers_for_memory(
                    min(worker_count, total_tasks),
                    max_task_bytes
                    or estimate_image_worker_bytes(1200, 1200, stage="geometry"),
                )
                if actual_workers <= 1:
                    for t in tasks:
                        _record_geom(_analyze_source_worker(t))
                else:
                    with ProcessPoolExecutor(max_workers=actual_workers) as pool:
                        it = iter(tasks)
                        in_flight = set()
                        for _ in range(min(total_tasks, actual_workers * 2)):
                            in_flight.add(pool.submit(_analyze_source_worker, next(it)))
                        while in_flight:
                            done, in_flight = wait(
                                in_flight, return_when=FIRST_COMPLETED
                            )
                            for fut in done:
                                _record_geom(fut.result())
                                nxt = next(it, None)
                                if nxt is not None:
                                    in_flight.add(
                                        pool.submit(_analyze_source_worker, nxt)
                                    )
            else:
                for t in tasks:
                    _record_geom(_analyze_source_worker(t))
    except BaseException as exc:
        repo.finish_job(
            job_id,
            status="failed",
            completed_items=analyzed,
            failed_items=max(errors, 1),
            message=f"Geometry analysis aborted: {type(exc).__name__}: {exc}",
        )
        raise

    if not rows:
        done_msg = (
            f"All {skipped} active source(s) already have geometry analyzed"
            if skipped > 0
            else "No active source files to analyze"
        )
    else:
        err_suffix = f", {errors} error(s)" if errors > 0 else ""
        if first_error is not None:
            err_suffix += f": {first_error}"
        done_msg = (
            f"Analyzed {analyzed} sources -> {total_frames_written} frames "
            f"({multiframe_sources} multi-frame, {bw_frames} B&W, {uninverted_frames} uninverted{err_suffix})"
        )

    job_status = (
        "failed" if (len(rows) > 0 and analyzed == 0 and errors > 0) else "completed"
    )
    repo.finish_job(
        job_id,
        status=job_status,
        completed_items=analyzed,
        failed_items=errors,
        message=done_msg,
    )

    return GeometrySummary(
        total_sources=total_active,
        analyzed=analyzed,
        skipped=skipped,
        multiframe_sources=multiframe_sources,
        total_frames_written=total_frames_written,
        bw_frames=bw_frames,
        uninverted_frames=uninverted_frames,
        needs_review_frames=needs_review_frames,
        errors=errors,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
