"""Structured VLM orientation & quartz date OCR analyzer with roll-level disambiguation."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from scansieve.ai.dates import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    MAX_ROLL_DATE_SPAN_DAYS,
    REVIEW_REASON_AMBIGUOUS_DATE,
    _resolve_single_frame_date,
    disambiguate_roll_dates,
    expand_two_digit_year,
    infer_date_candidates,
    is_valid_calendar_date,
)
from scansieve.ai.runtime import (
    AiRuntimeSettings,
    LlamaServerManager,
    VisionEndpointConfig,
    get_installed_runtime_info,
    load_ai_settings,
    validate_http_url,
)
from scansieve.ai.vlm_client import (
    _CORNER_JSON_SCHEMA,
    _CORNER_SYSTEM_PROMPT,
    _DATE_FORMAT_HINTS,
    _FRAME_JSON_SCHEMA,
    _ORIENTATION_GRID_PROMPT,
    _ORIENTATION_GRID_SCHEMA,
    _PANEL_TO_ROTATION_CW,
    _SYSTEM_PROMPT,
    _VLM_OPENER,
    MAX_VLM_RESPONSE_BYTES,
    CornerDateResponse,
    OrientationGridResponse,
    VlmFrameResponse,
    _encode_pil_jpeg_b64,
    _post_chat_completion,
    _redact_error_text,
    _SafeVlmRedirectHandler,
    _url_origin,
    build_orientation_grid_image,
    crop_corner_for_zoom,
    remap_corner_cw,
)
from scansieve.config import AppPaths, format_duration_short, get_app_paths
from scansieve.db.repository import CatalogRepository
from scansieve.imaging.color import (
    load_proxy_image,
    rotate_image_cw,
    to_float32_rgb,
    to_srgb_uint8,
)
from scansieve.imaging.geometry import FrameGeometry
from scansieve.imaging.loader import load_full_image
from scansieve.imaging.pipeline import FrameRecipe, apply_geometry_f32, apply_recipe
from scansieve.web.cache import invalidate_thumbnail

logger = logging.getLogger(__name__)

VLM_MAX_EDGE = 1536
CORNER_ZOOM_THRESHOLD = 0.85

REVIEW_REASON_LOW_ROTATION = "low_rotation_confidence"
REVIEW_REASON_BLANK_CORRUPT = "blank_or_corrupt"
_VLM_MANAGED_REASONS = frozenset(
    {
        REVIEW_REASON_LOW_ROTATION,
        REVIEW_REASON_AMBIGUOUS_DATE,
        REVIEW_REASON_BLANK_CORRUPT,
    }
)

__all__ = [
    "CORNER_ZOOM_THRESHOLD",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "MAX_ROLL_DATE_SPAN_DAYS",
    "MAX_VLM_RESPONSE_BYTES",
    "REVIEW_REASON_AMBIGUOUS_DATE",
    "REVIEW_REASON_BLANK_CORRUPT",
    "REVIEW_REASON_LOW_ROTATION",
    "VLM_MAX_EDGE",
    "CornerDateResponse",
    "OrientationGridResponse",
    "VlmAnalysisSummary",
    "VlmFrameResponse",
    "_SafeVlmRedirectHandler",
    "_VLM_OPENER",
    "_post_chat_completion",
    "_redact_error_text",
    "_resolve_single_frame_date",
    "_url_origin",
    "analyze_catalog_vlm",
    "analyze_single_frame",
    "build_orientation_grid_image",
    "crop_corner_for_zoom",
    "disambiguate_roll_dates",
    "expand_two_digit_year",
    "infer_date_candidates",
    "is_valid_calendar_date",
    "remap_corner_cw",
    "rotate_image_cw",
]


@dataclass(frozen=True, slots=True)
class VlmAnalysisSummary:
    """Aggregate summary of a VLM analysis run."""

    total_frames: int
    analyzed: int
    errors: int
    rotated_frames: int
    dated_frames: int
    corner_zoom_queries: int
    roll_resolved_frames: int
    needs_review_frames: int
    elapsed_ms: float


def _load_frame_working_srgb(
    paths: AppPaths,
    row: Any,
) -> Image.Image:
    """Render cropped, deskewed (at rotation=0), recipe-applied sRGB image for VLM inspection."""
    proxy_rel = row["proxy_rel_path"]
    proxy_abs = (paths.data_dir / str(proxy_rel)) if proxy_rel else None
    abs_path = Path(str(row["abs_path_norm"]))

    used_srgb_preview = False
    if proxy_abs is not None and proxy_abs.is_file():
        src_arr = load_proxy_image(proxy_abs)
    elif abs_path.is_file():
        src_arr, _ = load_full_image(abs_path)
    else:
        preview_rel = row["preview_rel_path"]
        preview_abs = (paths.data_dir / str(preview_rel)) if preview_rel else None
        if preview_abs is None or not preview_abs.is_file():
            raise FileNotFoundError(
                f"No accessible proxy, source, or preview for frame {row['id']}"
            )
        with Image.open(preview_abs) as im:
            src_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        used_srgb_preview = True

    f32, _ = to_float32_rgb(src_arr)

    geom = FrameGeometry(
        frame_index=int(row["frame_index"]),
        crop_x=float(row["crop_x"]),
        crop_y=float(row["crop_y"]),
        crop_w=float(row["crop_w"]),
        crop_h=float(row["crop_h"]),
        deskew_deg=float(row["deskew_deg"]),
        crop_confidence=float(row["crop_confidence"]),
        rotation_deg=0,
    )
    cropped_f32 = apply_geometry_f32(f32, geom)
    recipe = FrameRecipe.from_json_str(row["recipe_json"])
    cropped_f32 = apply_recipe(cropped_f32, recipe, is_bw=bool(row["is_bw"]))

    if used_srgb_preview:
        icc_bytes = None
    else:
        icc_raw = row["icc_bytes"]
        icc_bytes = bytes(icc_raw) if icc_raw is not None else None
    return to_srgb_uint8(cropped_f32, icc_bytes)


def _should_run_corner_zoom(resp: VlmFrameResponse, *, corner_zoom: bool) -> bool:
    if not corner_zoom:
        return False
    if resp.has_date_stamp:
        return True
    if resp.date_confidence < CORNER_ZOOM_THRESHOLD and (
        resp.stamp_corner is not None or resp.raw_date_text is not None
    ):
        return True
    return False


def analyze_single_frame(
    paths: AppPaths,
    row: Any,
    endpoint: VisionEndpointConfig,
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    corner_zoom: bool = True,
    verify_orientation: bool = True,
    date_format: str = "auto",
    supervisor: LlamaServerManager | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run Pass 1 (+ 2x2 upright orientation verification + optional corner zoom) VLM inference.

    Returns ``(db_update_kwargs, used_corner_zoom)``.
    """
    pil_base = _load_frame_working_srgb(paths, row)
    b64_main = _encode_pil_jpeg_b64(pil_base, max_edge=VLM_MAX_EDGE, quality=92)
    date_hint = _DATE_FORMAT_HINTS.get(date_format, "")
    pass1_user_text = (
        "Inspect this film scan frame. Determine the clockwise rotation (0, 90, 180, or 270) "
        "needed to make it upright, and check for an imprinted quartz date stamp."
    )
    if date_hint:
        pass1_user_text = f"{pass1_user_text}\n{date_hint}"

    raw_pass1 = _post_chat_completion(
        endpoint,
        system_prompt=_SYSTEM_PROMPT,
        user_text=pass1_user_text,
        image_b64=b64_main,
        schema_name="frame_vlm_analysis",
        json_schema=_FRAME_JSON_SCHEMA,
        supervisor=supervisor,
    )
    pass1 = VlmFrameResponse.model_validate(raw_pass1)

    final_rot = int(pass1.rotation_deg)
    rot_conf = float(pass1.rotation_confidence)
    rot_uncertain = pass1.scene_top_direction == "unclear"
    grid_note: str | None = None

    if verify_orientation and not pass1.is_blank_or_corrupt:
        pil_grid = build_orientation_grid_image(pil_base)
        b64_grid = _encode_pil_jpeg_b64(pil_grid, max_edge=1120, quality=90)
        raw_grid = _post_chat_completion(
            endpoint,
            system_prompt=_ORIENTATION_GRID_PROMPT,
            user_text=(
                "Compare panels A (top-left), B (top-right), C (bottom-left), and D (bottom-right) "
                "and select the single upright panel."
            ),
            image_b64=b64_grid,
            schema_name="orientation_grid_verify",
            json_schema=_ORIENTATION_GRID_SCHEMA,
            supervisor=supervisor,
        )
        grid_resp = OrientationGridResponse.model_validate(raw_grid)
        if grid_resp.upright_panel in _PANEL_TO_ROTATION_CW:
            verified_rot = _PANEL_TO_ROTATION_CW[grid_resp.upright_panel]
            grid_conf = float(grid_resp.confidence)
            if verified_rot == final_rot:
                rot_conf = max(rot_conf, grid_conf)
                rot_uncertain = False
                grid_note = f"grid={grid_resp.upright_panel}({final_rot}°)"
            else:
                rot_uncertain = grid_conf < 0.90
                rot_conf = grid_conf
                final_rot = verified_rot
                grid_note = f"grid={grid_resp.upright_panel}({final_rot}°, disagreed)"
        else:
            rot_uncertain = True
            grid_note = "grid=unclear"

    used_zoom = False
    has_stamp = pass1.has_date_stamp
    raw_date = pass1.raw_date_text
    parsed_y = pass1.parsed_year
    parsed_m = pass1.parsed_month
    parsed_d = pass1.parsed_day
    model_ambig = pass1.date_ambiguous
    date_conf = pass1.date_confidence

    if _should_run_corner_zoom(pass1, corner_zoom=corner_zoom):
        used_zoom = True
        raw_corner = pass1.stamp_corner or "bottom_right"
        corner = remap_corner_cw(
            raw_corner, (final_rot - int(pass1.rotation_deg)) % 360
        )
        pil_corner = crop_corner_for_zoom(
            pil_base,
            rotation_deg=final_rot,
            stamp_corner=corner,
        )
        b64_corner = _encode_pil_jpeg_b64(pil_corner, max_edge=768, quality=92)
        corner_user_text = (
            f"This is a full-resolution zoom of the {corner.replace('_', ' ')} corner after rotating upright. "
            "Confirm whether a quartz date stamp is present and transcribe its exact digits."
        )
        if date_hint:
            corner_user_text = f"{corner_user_text}\n{date_hint}"
        raw_pass2 = _post_chat_completion(
            endpoint,
            system_prompt=_CORNER_SYSTEM_PROMPT,
            user_text=corner_user_text,
            image_b64=b64_corner,
            schema_name="corner_date_ocr",
            json_schema=_CORNER_JSON_SCHEMA,
            supervisor=supervisor,
        )
        pass2 = CornerDateResponse.model_validate(raw_pass2)
        has_stamp = pass2.has_date_stamp
        if pass2.has_date_stamp:
            if pass2.raw_date_text is not None:
                raw_date = pass2.raw_date_text
            parsed_y = pass2.parsed_year if pass2.parsed_year is not None else parsed_y
            parsed_m = (
                pass2.parsed_month if pass2.parsed_month is not None else parsed_m
            )
            parsed_d = pass2.parsed_day if pass2.parsed_day is not None else parsed_d
            model_ambig = pass2.date_ambiguous
            date_conf = (
                max(date_conf, pass2.date_confidence)
                if pass2.date_confidence > 0
                else pass2.date_confidence
            )
        else:
            raw_date = None
            parsed_y = parsed_m = parsed_d = None
            model_ambig = False
            date_conf = pass2.date_confidence

    date_iso, date_ambig, _ = _resolve_single_frame_date(
        has_date_stamp=has_stamp,
        raw_date_text=raw_date,
        parsed_year=parsed_y,
        parsed_month=parsed_m,
        parsed_day=parsed_d,
        model_ambiguous=model_ambig,
        preferred_format=date_format,
    )

    date_source = (
        "vlm"
        if (has_stamp and (date_iso is not None or raw_date is not None))
        else "none"
    )

    try:
        existing_reasons = json.loads(row["review_reasons_json"] or "[]")
        if not isinstance(existing_reasons, list):
            existing_reasons = []
    except (TypeError, json.JSONDecodeError):
        existing_reasons = []

    kept_reasons = [str(r) for r in existing_reasons if r not in _VLM_MANAGED_REASONS]
    vlm_reasons: list[str] = []
    if rot_conf < confidence_threshold or rot_uncertain:
        vlm_reasons.append(REVIEW_REASON_LOW_ROTATION)
    if str(row["date_source"] or "") != "manual" and (
        date_ambig
        or (has_stamp and (date_iso is None or date_conf < confidence_threshold))
    ):
        vlm_reasons.append(REVIEW_REASON_AMBIGUOUS_DATE)
    if pass1.is_blank_or_corrupt:
        vlm_reasons.append(REVIEW_REASON_BLANK_CORRUPT)

    merged_reasons = list(dict.fromkeys([*kept_reasons, *vlm_reasons]))
    needs_review = bool(merged_reasons)

    notes_parts = [p for p in (pass1.notes, pass1.orientation_cue, grid_note) if p]
    combined_notes = " | ".join(notes_parts) if notes_parts else None

    update_payload = {
        "rotation_deg": int(final_rot),
        "rotation_confidence": float(rot_conf),
        "date_raw_text": raw_date,
        "date_iso": date_iso,
        "date_source": date_source,
        "date_ambiguous": bool(date_ambig),
        "date_confidence": float(date_conf),
        "needs_review": needs_review,
        "review_reasons": merged_reasons,
        "vlm_notes": combined_notes,
    }
    return update_payload, used_zoom


def _resolve_endpoint_for_run(
    paths: AppPaths,
    settings: AiRuntimeSettings,
    *,
    endpoint_url: str | None = None,
    model_name: str | None = None,
    supervisor: LlamaServerManager | None = None,
) -> tuple[VisionEndpointConfig, LlamaServerManager | None]:
    """Resolve either an external endpoint or start/use managed LlamaServerManager."""
    if endpoint_url:
        override_url = validate_http_url(endpoint_url.strip())
        configured_origin = (
            _url_origin(settings.external_base_url)
            if settings.external_base_url.strip()
            else None
        )
        same_origin = (
            configured_origin is not None
            and _url_origin(override_url) == configured_origin
        )
        return (
            VisionEndpointConfig(
                base_url=override_url,
                model_name=(model_name or settings.external_model or "vlm").strip(),
                api_key=(settings.external_api_key or None) if same_origin else None,
                is_managed=False,
            ),
            None,
        )

    if settings.mode == "external":
        if not settings.external_base_url.strip():
            raise ValueError(
                "External AI endpoint mode is enabled, but external_base_url is empty."
            )
        return (
            VisionEndpointConfig(
                base_url=settings.external_base_url.strip(),
                model_name=(model_name or settings.external_model or "vlm").strip(),
                api_key=settings.external_api_key or None,
                is_managed=False,
            ),
            None,
        )

    info = get_installed_runtime_info(paths, profile_id=settings.model_profile)
    if not info.installed:
        raise RuntimeError(
            "Local VLM runtime/model is not installed in data/runtime/. "
            "Run 'scansieve ai download' (or use Settings -> AI Runtime in the web UI), "
            "or provide --endpoint URL."
        )

    mgr = supervisor or LlamaServerManager(
        paths,
        backend=settings.backend,
        model_profile=settings.model_profile,
        gpu_layers=settings.gpu_layers,
        ctx_size=settings.ctx_size,
        parallel_slots=settings.parallel_slots,
        idle_timeout_s=float(settings.idle_timeout_s),
    )
    ep = mgr.build_endpoint_config()
    return ep, mgr


_MAX_AI_LOG_BYTES = 5 * 1024 * 1024  # 5 MiB rotation cap


def _append_ai_log(logs_dir: Path, line: str) -> None:
    try:
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / "ai_analysis.log"
        if log_path.is_file() and log_path.stat().st_size >= _MAX_AI_LOG_BYTES:
            backup = logs_dir / "ai_analysis.log.1"
            log_path.replace(backup)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(line)
    except OSError:
        pass


def analyze_catalog_vlm(
    *,
    paths: AppPaths | None = None,
    reanalyze: bool = False,
    endpoint_url: str | None = None,
    model_name: str | None = None,
    confidence_threshold: float | None = None,
    corner_zoom: bool | None = None,
    verify_orientation: bool = True,
    date_format: str | None = None,
    job_id: int | None = None,
    supervisor: LlamaServerManager | None = None,
    stop_supervisor_on_finish: bool = True,
    cancel_event: threading.Event | None = None,
) -> VlmAnalysisSummary:
    """Run VLM orientation + quartz date analysis and roll disambiguation over catalog frames."""
    t0 = time.perf_counter()
    app_paths = paths or get_app_paths()
    repo = CatalogRepository(app_paths.db_path)
    settings = load_ai_settings(repo)

    if settings.mode == "disabled" and not endpoint_url:
        raise RuntimeError("AI analysis is disabled in settings (--no-ai mode).")

    eff_threshold = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else settings.confidence_threshold
    )
    eff_corner_zoom = settings.corner_zoom if corner_zoom is None else bool(corner_zoom)
    eff_date_format = str(
        date_format if date_format is not None else settings.date_format
    )

    rows = repo.list_frames_for_vlm(reanalyze=reanalyze)
    total = len(rows)

    if job_id is None:
        job_id = repo.create_job(
            "analyze_vlm",
            total_items=total,
            message=f"Queued VLM analysis for {total} frame(s)",
        )
    else:
        repo.update_job(
            job_id,
            status="running",
            total_items=total,
            completed_items=0,
            failed_items=0,
            message=f"Starting VLM analysis for {total} frame(s)",
        )

    if total == 0:
        repo.finish_job(
            job_id,
            status="completed",
            completed_items=0,
            failed_items=0,
            message="No unanalyzed frames found",
        )
        return VlmAnalysisSummary(
            total_frames=0,
            analyzed=0,
            errors=0,
            rotated_frames=0,
            dated_frames=0,
            corner_zoom_queries=0,
            roll_resolved_frames=0,
            needs_review_frames=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    managed_mgr: LlamaServerManager | None = None
    analyzed = 0
    errors = 0
    rotated_frames = 0
    dated_frames = 0
    zoom_count = 0
    needs_review_frames = 0
    touched_folders: set[tuple[int, str]] = set()
    analyzed_frame_ids: list[int] = []
    was_cancelled = False

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    try:
        if _is_cancelled():
            was_cancelled = True
        else:
            connect_msg = (
                "Connecting to external VLM endpoint..."
                if (endpoint_url or settings.mode == "external")
                else "Loading local VLM runtime & model into memory/VRAM..."
            )
            repo.update_job(job_id, message=connect_msg)
            endpoint, managed_mgr = _resolve_endpoint_for_run(
                app_paths,
                settings,
                endpoint_url=endpoint_url,
                model_name=model_name,
                supervisor=supervisor,
            )

            infer_t0 = time.monotonic()
            error_samples: list[str] = []
            for idx, row in enumerate(rows, start=1):
                if _is_cancelled():
                    was_cancelled = True
                    break
                fid = int(row["id"])
                rel_path = str(row["rel_path"])
                folder_idx = rel_path.rfind("/")
                folder = rel_path[:folder_idx] if folder_idx >= 0 else ""

                done_so_far = idx - 1
                if done_so_far > 0:
                    avg_s = (time.monotonic() - infer_t0) / done_so_far
                    eta_str = format_duration_short(avg_s * (total - done_so_far))
                    pre_msg = f"AI {idx}/{total} ({avg_s:.1f}s/frame, ETA ~{eta_str}): {rel_path}"
                else:
                    pre_msg = f"AI {idx}/{total}: {rel_path}"
                repo.update_job(
                    job_id,
                    completed_items=done_so_far,
                    failed_items=errors,
                    message=pre_msg,
                )

                try:
                    upd, used_zoom = analyze_single_frame(
                        app_paths,
                        row,
                        endpoint,
                        confidence_threshold=eff_threshold,
                        corner_zoom=eff_corner_zoom,
                        verify_orientation=verify_orientation,
                        date_format=eff_date_format,
                        supervisor=managed_mgr,
                    )
                    if managed_mgr is not None:
                        managed_mgr.touch()

                    applied = repo.apply_vlm_frame_result(
                        fid,
                        expected_revision=int(row["revision"]),
                        **upd,
                    )
                    if not applied:
                        logger.info(
                            "Skipped stale VLM write for %s (frame modified mid-job)",
                            rel_path,
                        )
                        continue
                    invalidate_thumbnail(app_paths, fid)
                    _append_ai_log(
                        app_paths.logs_dir,
                        f"{rel_path} | rot={upd['rotation_deg']} ({upd['rotation_confidence']:.2f}) | "
                        f"date={upd['date_iso'] or upd['date_raw_text'] or '-'} | notes={upd['vlm_notes'] or '-'}\n",
                    )
                    analyzed += 1
                    analyzed_frame_ids.append(fid)
                    if used_zoom:
                        zoom_count += 1
                    if upd["rotation_deg"] != 0:
                        rotated_frames += 1
                    if upd["date_iso"] is not None:
                        dated_frames += 1
                    if upd["needs_review"]:
                        needs_review_frames += 1
                    touched_folders.add((int(row["root_id"]), folder))
                except Exception as exc:
                    if _is_cancelled():
                        was_cancelled = True
                        break
                    errors += 1
                    err_entry = f"{rel_path}: {type(exc).__name__}: {exc}"
                    logger.warning("VLM analysis failed for %s", err_entry)
                    if len(error_samples) < 5:
                        error_samples.append(err_entry)
                    _append_ai_log(
                        app_paths.logs_dir,
                        f"{rel_path} | ERROR: {type(exc).__name__}: {exc}\n",
                    )

                if _is_cancelled():
                    was_cancelled = True
                    break

                avg_s = (time.monotonic() - infer_t0) / idx
                eta_s = avg_s * (total - idx)
                eta_suffix = (
                    f", ETA ~{format_duration_short(eta_s)}" if idx < total else ""
                )
                repo.update_job(
                    job_id,
                    completed_items=idx,
                    failed_items=errors,
                    message=f"Analyzed {idx}/{total} ({avg_s:.1f}s/frame{eta_suffix}) - {rel_path}",
                )

        roll_resolved = disambiguate_roll_dates(
            repo,
            touched_folders,
            confidence_threshold=eff_threshold,
        )
        if analyzed_frame_ids:
            dated_frames, needs_review_frames = repo.count_dated_and_review_frames(
                analyzed_frame_ids
            )

        if was_cancelled:
            repo.finish_job(
                job_id,
                status="cancelled",
                completed_items=analyzed,
                failed_items=errors,
                message=(
                    f"Cancelled after {analyzed}/{total} frames "
                    f"({rotated_frames} rotated, {dated_frames} dated)"
                ),
            )
        else:
            job_status = (
                "failed"
                if (total > 0 and analyzed == 0 and errors > 0)
                else "completed"
            )
            err_suffix = f", {errors} error(s)" if errors > 0 else ""
            if error_samples:
                err_suffix += f": {error_samples[0]}"
            repo.finish_job(
                job_id,
                status=job_status,
                completed_items=analyzed,
                failed_items=errors,
                message=(
                    f"VLM analyzed {analyzed}/{total} frames "
                    f"({rotated_frames} rotated, {dated_frames} dated, {roll_resolved} roll-resolved{err_suffix})"
                ),
            )
        return VlmAnalysisSummary(
            total_frames=total,
            analyzed=analyzed,
            errors=errors,
            rotated_frames=rotated_frames,
            dated_frames=dated_frames,
            corner_zoom_queries=zoom_count,
            roll_resolved_frames=roll_resolved,
            needs_review_frames=needs_review_frames,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except Exception as exc:
        if _is_cancelled():
            repo.finish_job(
                job_id,
                status="cancelled",
                completed_items=analyzed,
                failed_items=errors,
                message=f"Cancelled after {analyzed}/{total} frames",
            )
            return VlmAnalysisSummary(
                total_frames=total,
                analyzed=analyzed,
                errors=errors,
                rotated_frames=rotated_frames,
                dated_frames=dated_frames,
                corner_zoom_queries=zoom_count,
                roll_resolved_frames=0,
                needs_review_frames=needs_review_frames,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        repo.finish_job(
            job_id,
            status="failed",
            completed_items=analyzed,
            failed_items=max(1, errors),
            message=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        if managed_mgr is not None and stop_supervisor_on_finish:
            managed_mgr.stop()
