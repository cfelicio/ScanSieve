"""Parallel catalog geometry and image-state analysis runner."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from scansieve.config import AppPaths, default_worker_count, get_app_paths
from scansieve.db.repository import CatalogRepository, FrameAnalysisPayload
from scansieve.imaging.color import load_proxy_image
from scansieve.imaging.detect import detect_image_state
from scansieve.imaging.geometry import analyze_image_geometry
from scansieve.imaging.loader import load_full_image
from scansieve.imaging.pipeline import FrameRecipe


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
            reasons = tuple(dict.fromkeys([*frame_geom.review_reasons, *state.review_reasons]))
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
    for row in rows:
        proxy_rel = row["proxy_rel_path"]
        proxy_abs = (app_paths.data_dir / proxy_rel) if proxy_rel else None
        icc_raw = row["icc_bytes"]
        tasks.append(
            _GeometryTask(
                source_file_id=int(row["id"]),
                abs_path=Path(str(row["abs_path_norm"])),
                proxy_abs=proxy_abs,
                icc_bytes=bytes(icc_raw) if icc_raw is not None else None,
                force_split=force_split,
            )
        )

    worker_count = workers if workers is not None and workers >= 1 else default_worker_count()
    results: list[_GeometryWorkerResult] = []
    if tasks:
        if len(tasks) > 1 and worker_count > 1:
            actual_workers = min(worker_count, len(tasks))
            with ProcessPoolExecutor(max_workers=actual_workers) as pool:
                results = list(pool.map(_analyze_source_worker, tasks))
        else:
            results = [_analyze_source_worker(t) for t in tasks]

    analyzed = 0
    multiframe_sources = 0
    total_frames_written = 0
    bw_frames = 0
    uninverted_frames = 0
    needs_review_frames = 0
    errors = 0

    for res in results:
        if res.error_message is not None:
            errors += 1
            continue
        repo.apply_geometry_analysis(
            res.source_file_id,
            is_multiframe=res.is_multiframe,
            frames=res.frames,
        )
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

    if not rows:
        done_msg = (
            f"All {skipped} active source(s) already have geometry analyzed"
            if skipped > 0
            else "No active source files to analyze"
        )
    else:
        done_msg = (
            f"Analyzed {analyzed} sources -> {total_frames_written} frames "
            f"({multiframe_sources} multi-frame, {bw_frames} B&W, {uninverted_frames} uninverted)"
        )

    repo.finish_job(
        job_id,
        status="completed",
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
