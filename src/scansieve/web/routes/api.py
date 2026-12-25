"""REST API router for the ScanSieve loopback HTTP server."""

from __future__ import annotations

import datetime as dt
import io
import json
import logging
import math
import re
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from pydantic import ValidationError

from scansieve.ai.manifest import (
    VALID_BACKENDS,
    VALID_MODEL_PROFILES,
    export_manifest_dict,
)
from scansieve.ai.runtime import (
    AiRuntimeSettings,
    get_runtime_status,
    load_ai_settings,
    save_ai_settings,
    validate_http_url,
)
from scansieve.config import AppPaths, PREVIEW_JPEG_MAX_EDGE, PREVIEW_JPEG_QUALITY
from scansieve.db.repository import CatalogRepository, FrameAnalysisPayload
from scansieve.export.profile import ExportProfile, PRESET_FOLDER_TEMPLATES
from scansieve.export.runner import (
    create_export_run_with_stats,
    preview_export_paths,
)
from scansieve.export.writer import get_export_capabilities
from scansieve.imaging.color import get_srgb_icc_bytes, resize_max_edge, to_srgb_uint8
from scansieve.imaging.detect import detect_image_state
from scansieve.imaging.geometry import FrameGeometry, analyze_image_geometry
from scansieve.imaging.pipeline import FrameRecipe
from scansieve.web.cache import (
    ProxyMemoryCache,
    get_or_build_thumbnail,
    invalidate_thumbnail,
    invalidate_thumbnails,
    render_frame_jpeg,
)
from scansieve.web.fs import create_directory, filesystem_roots, list_directory
from scansieve.web.jobs import BackgroundJobRunner, JobNotCancellableError

_RE_ROOT_ID = re.compile(r"^/api/roots/(\d+)$")
_RE_ROOT_RESCAN = re.compile(r"^/api/roots/(\d+)/rescan$")
_RE_JOB_ID = re.compile(r"^/api/jobs/(\d+)$")
_RE_JOB_CANCEL = re.compile(r"^/api/jobs/(\d+)/cancel$")
_RE_FRAME_ID = re.compile(r"^/api/frames/(\d+)$")
_RE_FRAME_THUMB = re.compile(r"^/api/frames/(\d+)/thumb$")
_RE_FRAME_RENDER = re.compile(r"^/api/frames/(\d+)/render$")
_RE_SOURCE_FRAMES = re.compile(r"^/api/sources/(\d+)/frames$")
_RE_SOURCE_PREVIEW = re.compile(r"^/api/sources/(\d+)/preview$")
_RE_EXPORT_ID = re.compile(r"^/api/exports/(\d+)$")
_RE_EXPORT_RETRY = re.compile(r"^/api/exports/(\d+)/retry$")

_VALID_STATUSES = frozenset({"pending", "approved", "rejected"})
_VALID_CROP_ASPECT_MODES = frozenset(
    {"keep", "free", "source", "3:2", "2:3", "4:3", "3:4", "6:7", "1:1", "16:9"}
)
_VALID_ROTATIONS = frozenset({0, 90, 180, 270})
_VALID_DATE_SOURCES = frozenset({"vlm", "roll_propagated", "manual", "none"})
_MAX_EXPORT_WORKERS = 32
logger = logging.getLogger(__name__)


def _require_bool(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    raise ValueError(f"{name} must be a boolean")


def _require_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer")
    return val


def _require_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a number")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be a finite number")
    return f


def _require_int_list(val: Any, name: str) -> list[int]:
    if not isinstance(val, list):
        raise ValueError(f"{name} must be a list of integers")
    return [_require_int(item, f"{name}[]") for item in val]


def _validate_workers(val: Any) -> int:
    workers = _require_int(val, "workers")
    if workers < 1 or workers > _MAX_EXPORT_WORKERS:
        raise ValueError(f"workers must be between 1 and {_MAX_EXPORT_WORKERS}")
    return workers


@dataclass(frozen=True, slots=True)
class ApiResponse:
    """Serialized HTTP response returned by API route handlers."""

    status: int
    content_type: str
    body: bytes
    cache_control: str = "no-store"


def json_response(data: Any, status: int = HTTPStatus.OK) -> ApiResponse:
    return ApiResponse(
        status=int(status),
        content_type="application/json; charset=utf-8",
        body=json.dumps(data).encode("utf-8"),
        cache_control="no-store",
    )


def error_response(message: str, status: int = HTTPStatus.BAD_REQUEST) -> ApiResponse:
    return json_response({"error": message}, status=status)


def _parse_bool_param(raw: str | None) -> bool | None:
    if raw is None or raw == "":
        return None
    val = raw.strip().lower()
    if val in ("1", "true", "yes"):
        return True
    if val in ("0", "false", "no"):
        return False
    raise ValueError(f"Invalid boolean parameter: {raw!r}")


def _parse_int_param(raw: str | None, *, default: int | None = None) -> int | None:
    if raw is None or raw == "":
        return default
    return int(raw)


def _first(qs: dict[str, list[str]], key: str) -> str | None:
    vals = qs.get(key)
    return vals[0] if vals else None


def _validate_unit_float(val: Any, name: str) -> float:
    f = _require_float(val, name)
    if f < 0.0 or f > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0]")
    return round(f, 6)


def _validate_iso_date(raw: str) -> str:
    try:
        parsed = dt.date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date (expected YYYY-MM-DD): {raw!r}") from exc
    return parsed.isoformat()


def _parse_json_body(raw_body: bytes) -> dict[str, Any]:
    if not raw_body:
        return {}
    try:
        parsed = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON request body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object")
    return parsed


class ApiRouter:
    """Dispatches ScanSieve REST API requests against CatalogRepository & cache."""

    def __init__(
        self,
        *,
        paths: AppPaths,
        repo: CatalogRepository,
        proxy_cache: ProxyMemoryCache,
        job_runner: BackgroundJobRunner,
        no_ai: bool = False,
    ) -> None:
        self.paths = paths
        self.repo = repo
        self.proxy_cache = proxy_cache
        self.job_runner = job_runner
        self.no_ai = no_ai

    def dispatch(
        self,
        method: str,
        path: str,
        query_string: str,
        raw_body: bytes,
    ) -> ApiResponse:
        qs = parse_qs(query_string, keep_blank_values=True)
        try:
            if method == "GET":
                return self._handle_get(path, qs)
            if method == "POST":
                return self._handle_post(path, raw_body)
            if method == "PATCH":
                return self._handle_patch(path, raw_body)
            if method == "DELETE":
                return self._handle_delete(path)
            return error_response(
                f"Method {method} not allowed", HTTPStatus.METHOD_NOT_ALLOWED
            )
        except LookupError as exc:
            return error_response(str(exc), HTTPStatus.NOT_FOUND)
        except JobNotCancellableError as exc:
            return error_response(str(exc), HTTPStatus.CONFLICT)
        except (ValueError, TypeError, ValidationError) as exc:
            return error_response(str(exc), HTTPStatus.BAD_REQUEST)
        except FileNotFoundError as exc:
            return error_response(str(exc), HTTPStatus.NOT_FOUND)
        except Exception:  # pragma: no cover - defensive server boundary
            logger.exception("Unhandled API error on %s %s", method, path)
            return error_response(
                "Internal server error", HTTPStatus.INTERNAL_SERVER_ERROR
            )

    def _get_crop_aspect_mode(self) -> str:
        raw_crop_cfg = self.repo.get_setting("crop_settings", {})
        crop_aspect = (
            raw_crop_cfg.get("aspect_mode", "keep")
            if isinstance(raw_crop_cfg, dict)
            else "keep"
        )
        return crop_aspect if crop_aspect in _VALID_CROP_ASPECT_MODES else "keep"

    def _handle_get(self, path: str, qs: dict[str, list[str]]) -> ApiResponse:
        if path == "/api/roots":
            return json_response(
                {
                    "roots": self.repo.list_roots_with_stats(),
                    "counts": self.repo.get_filter_counts(),
                }
            )

        if path == "/api/fs/roots":
            return json_response({"items": filesystem_roots()})

        if path == "/api/fs/list":
            raw_dir = _first(qs, "path")
            return json_response(list_directory(raw_dir))

        if path == "/api/summary":
            root_id = _parse_int_param(_first(qs, "root_id"))
            folder = _first(qs, "folder")
            if folder == "":
                folder = None
            return json_response(
                {
                    "counts": self.repo.get_filter_counts(
                        root_id=root_id, folder=folder
                    ),
                    "catalog": self.repo.get_status_summary(),
                    "unanalyzed_geometry": len(
                        self.repo.list_sources_for_geometry(recompute=False)
                    ),
                    "crop_settings": {"aspect_mode": self._get_crop_aspect_mode()},
                }
            )

        if path == "/api/crop/settings":
            return json_response({"aspect_mode": self._get_crop_aspect_mode()})

        if path == "/api/ai/status":
            running, port = self.job_runner.get_llama_server_info()
            status_payload = get_runtime_status(
                self.paths,
                self.repo,
                no_ai_flag=self.no_ai,
                server_running=running,
                server_port=port,
            )
            status_payload["manifest"] = export_manifest_dict()
            status_payload["unanalyzed_count"] = len(
                self.repo.list_frames_for_vlm(reanalyze=False)
            )
            return json_response(status_payload)

        if path == "/api/export/settings":
            saved = self.repo.get_setting("export_settings", {})
            if not isinstance(saved, dict):
                saved = {}
            try:
                profile = ExportProfile.model_validate(saved.get("profile") or {})
            except ValidationError:
                logger.warning(
                    "Corrupt export_settings profile in SQLite; falling back to defaults"
                )
                profile = ExportProfile()
            return json_response(
                {
                    "destination_path": saved.get("destination_path") or "",
                    "profile": profile.model_dump(),
                    "capabilities": get_export_capabilities(),
                }
            )

        if path == "/api/exports":
            raw_limit = _parse_int_param(_first(qs, "limit"), default=20)
            limit = 20 if raw_limit is None else max(1, min(100, raw_limit))
            return json_response({"runs": self.repo.list_export_runs(limit=limit)})

        if m := _RE_EXPORT_ID.match(path):
            run_id = int(m.group(1))
            item_status = _first(qs, "status") or None
            if item_status is not None and item_status not in (
                "queued",
                "done",
                "failed",
            ):
                raise ValueError(f"Invalid export item status: {item_status!r}")
            run = self.repo.get_export_run(
                run_id, include_items=True, item_status=item_status
            )
            if run is None:
                raise LookupError(f"Export run {run_id} not found")
            return json_response(run)

        if path == "/api/jobs":
            raw_limit = _parse_int_param(_first(qs, "limit"), default=25)
            limit = 25 if raw_limit is None else max(1, min(100, raw_limit))
            status = _first(qs, "status") or None
            if status is not None and status not in (
                "queued",
                "running",
                "completed",
                "failed",
                "cancelled",
            ):
                raise ValueError(f"Invalid job status filter: {status!r}")
            jobs = self.repo.list_jobs(limit=limit, status=status)
            active_count = self.repo.count_active_jobs()
            return json_response({"jobs": jobs, "active_count": active_count})

        if m := _RE_JOB_ID.match(path):
            job_id = int(m.group(1))
            job = self.repo.get_job(job_id)
            if job is None:
                raise LookupError(f"Job {job_id} not found")
            return json_response(job)

        if path == "/api/frames":
            root_id = _parse_int_param(_first(qs, "root_id"))
            folder = _first(qs, "folder")
            if folder is not None and folder == "__all__":
                folder = None
            exact_folder = _parse_bool_param(_first(qs, "exact_folder")) or False
            status = _first(qs, "status") or None
            if status is not None and status not in _VALID_STATUSES:
                raise ValueError(f"Invalid status filter: {status!r}")
            needs_review = _parse_bool_param(_first(qs, "needs_review"))
            is_bw = _parse_bool_param(_first(qs, "is_bw"))
            is_uninverted_neg = _parse_bool_param(_first(qs, "is_uninverted_neg"))
            is_multiframe = _parse_bool_param(_first(qs, "is_multiframe"))
            date_state = _first(qs, "date_state") or None
            if date_state is not None and date_state not in (
                "dated",
                "undated",
                "ambiguous",
            ):
                raise ValueError(f"Invalid date_state filter: {date_state!r}")
            q = _first(qs, "q") or None
            sort = _first(qs, "sort") or "path"
            order = _first(qs, "order") or "asc"
            page = max(1, _parse_int_param(_first(qs, "page"), default=1) or 1)
            per_page = max(
                1,
                min(500, _parse_int_param(_first(qs, "per_page"), default=100) or 100),
            )

            items, total = self.repo.list_frames(
                root_id=root_id,
                folder=folder,
                exact_folder=exact_folder,
                status=status,
                needs_review=needs_review,
                is_bw=is_bw,
                is_uninverted_neg=is_uninverted_neg,
                is_multiframe=is_multiframe,
                date_state=date_state,
                q=q,
                sort=sort,
                order=order,
                page=page,
                per_page=per_page,
            )
            counts = self.repo.get_filter_counts(
                root_id=root_id,
                folder=folder,
                exact_folder=exact_folder,
            )
            total_pages = max(1, math.ceil(total / per_page)) if total > 0 else 1
            return json_response(
                {
                    "items": items,
                    "total": total,
                    "page": page,
                    "per_page": per_page,
                    "total_pages": total_pages,
                    "counts": counts,
                }
            )

        if m := _RE_FRAME_ID.match(path):
            frame_id = int(m.group(1))
            detail = self.repo.get_frame_detail(frame_id)
            if detail is None:
                raise LookupError(f"Frame {frame_id} not found")
            return json_response(detail)

        if m := _RE_FRAME_THUMB.match(path):
            frame_id = int(m.group(1))
            row = self.repo.get_frame_with_source(frame_id)
            if row is None:
                raise LookupError(f"Frame {frame_id} not found")
            jpeg_bytes = get_or_build_thumbnail(self.paths, self.proxy_cache, row)
            cache_header = "public, max-age=3600" if _first(qs, "v") else "no-cache"
            return ApiResponse(
                status=HTTPStatus.OK,
                content_type="image/jpeg",
                body=jpeg_bytes,
                cache_control=cache_header,
            )

        if m := _RE_FRAME_RENDER.match(path):
            frame_id = int(m.group(1))
            row = self.repo.get_frame_with_source(frame_id)
            if row is None:
                raise LookupError(f"Frame {frame_id} not found")

            mode = (_first(qs, "mode") or "after").strip().lower()
            if mode not in ("before", "after"):
                raise ValueError(
                    f"Invalid render mode {mode!r}; expected 'before' or 'after'"
                )

            recipe_override: FrameRecipe | None = None
            raw_recipe = _first(qs, "preview_recipe")
            if raw_recipe:
                recipe_override = FrameRecipe.from_json_str(raw_recipe)

            # Optional transient geometry/bw overrides for instant canvas tweaking
            geom_override: FrameGeometry | None = None
            has_geom_override = any(
                _first(qs, k) is not None
                for k in (
                    "crop_x",
                    "crop_y",
                    "crop_w",
                    "crop_h",
                    "deskew_deg",
                    "rotation_deg",
                )
            )
            if has_geom_override:

                def _qf(name: str, fallback: float) -> float:
                    raw_v = _first(qs, name)
                    val = fallback if raw_v in (None, "") else float(raw_v)
                    if not math.isfinite(val):
                        raise ValueError(f"{name} must be finite")
                    return val

                cx = _qf("crop_x", float(row["crop_x"]))
                cy = _qf("crop_y", float(row["crop_y"]))
                cw = _qf("crop_w", float(row["crop_w"]))
                ch = _qf("crop_h", float(row["crop_h"]))
                deskew = _qf("deskew_deg", float(row["deskew_deg"]))
                raw_rot = _first(qs, "rotation_deg")
                rot = (
                    int(row["rotation_deg"]) if raw_rot in (None, "") else int(raw_rot)
                ) % 360
                if rot not in _VALID_ROTATIONS:
                    raise ValueError("rotation_deg must be one of 0, 90, 180, 270")
                geom_override = FrameGeometry(
                    frame_index=int(row["frame_index"]),
                    crop_x=max(0.0, min(0.98, cx)),
                    crop_y=max(0.0, min(0.98, cy)),
                    crop_w=max(0.02, min(1.0, cw)),
                    crop_h=max(0.02, min(1.0, ch)),
                    deskew_deg=max(-15.0, min(15.0, deskew)),
                    crop_confidence=float(row["crop_confidence"]),
                    rotation_deg=rot,
                )

            is_bw_override = _parse_bool_param(_first(qs, "is_bw"))
            jpeg_bytes = render_frame_jpeg(
                self.paths,
                self.proxy_cache,
                row,
                mode=mode,
                recipe_override=recipe_override,
                geom_override=geom_override,
                is_bw_override=is_bw_override,
                max_edge=PREVIEW_JPEG_MAX_EDGE,
                jpeg_quality=90,
            )
            return ApiResponse(
                status=HTTPStatus.OK,
                content_type="image/jpeg",
                body=jpeg_bytes,
                cache_control="no-store",
            )

        if m := _RE_SOURCE_PREVIEW.match(path):
            source_id = int(m.group(1))
            src = self.repo.get_source_info(source_id)
            if src is None:
                raise LookupError(f"Source file {source_id} not found")
            previews_root = self.paths.previews_dir.resolve()
            preview_rel = src["preview_rel_path"]
            if preview_rel:
                try:
                    preview_abs = (self.paths.data_dir / str(preview_rel)).resolve()
                except OSError:
                    preview_abs = None
                if (
                    preview_abs is not None
                    and preview_abs.is_relative_to(previews_root)
                    and preview_abs.is_file()
                ):
                    return ApiResponse(
                        status=HTTPStatus.OK,
                        content_type="image/jpeg",
                        body=preview_abs.read_bytes(),
                        cache_control="public, max-age=3600",
                    )

            # Regenerate on-the-fly from proxy or source if missing on disk
            proxy_rel = src["proxy_rel_path"]
            proxy_abs: Path | None = None
            if proxy_rel:
                try:
                    cand_proxy = (self.paths.data_dir / str(proxy_rel)).resolve()
                    if cand_proxy.is_relative_to(previews_root):
                        proxy_abs = cand_proxy
                except OSError:
                    proxy_abs = None
            arr = self.proxy_cache.get_source_image(
                source_id, proxy_abs, Path(str(src["abs_path_norm"]))
            )
            arr_resized = resize_max_edge(arr, PREVIEW_JPEG_MAX_EDGE)
            icc_raw = src["icc_bytes"]
            icc_bytes = bytes(icc_raw) if icc_raw is not None else None
            pil_img = to_srgb_uint8(arr_resized, icc_bytes)
            buf = io.BytesIO()
            pil_img.save(
                buf,
                format="JPEG",
                quality=PREVIEW_JPEG_QUALITY,
                optimize=True,
                icc_profile=get_srgb_icc_bytes(),
            )
            return ApiResponse(
                status=HTTPStatus.OK,
                content_type="image/jpeg",
                body=buf.getvalue(),
                cache_control="no-store",
            )

        raise LookupError(f"Unknown API endpoint: {path}")

    def _handle_post(self, path: str, raw_body: bytes) -> ApiResponse:
        body = _parse_json_body(raw_body)

        if path == "/api/fs/mkdir":
            parent_path = str(body.get("parent_path") or "").strip()
            folder_name = str(body.get("name") or "").strip()
            if not parent_path:
                raise ValueError("'parent_path' is required")
            created = create_directory(parent_path, folder_name)
            return json_response(created, status=HTTPStatus.CREATED)

        if path == "/api/roots":
            raw_path = body.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise ValueError("'path' must be a non-empty folder path")
            root_path = Path(raw_path.strip()).expanduser().resolve()
            if not root_path.exists() or not root_path.is_dir():
                raise FileNotFoundError(f"Folder does not exist: {root_path}")
            label = body.get("label")
            if label is not None and not isinstance(label, str):
                raise ValueError("'label' must be a string")
            auto_analyze = (
                _require_bool(body["auto_analyze"], "auto_analyze")
                if "auto_analyze" in body
                else True
            )

            root_id = self.repo.upsert_root(
                root_path, label=(label.strip() if label else None)
            )
            job_id = self.job_runner.submit_scan_and_geometry(
                root_path, auto_analyze=auto_analyze
            )
            return json_response(
                {
                    "root": self.repo.get_root(root_id),
                    "job": self.repo.get_job(job_id),
                },
                status=HTTPStatus.ACCEPTED,
            )

        if m := _RE_ROOT_RESCAN.match(path):
            root_id = int(m.group(1))
            root = self.repo.get_root(root_id)
            if root is None:
                raise LookupError(f"Root {root_id} not found")
            job_id = self.job_runner.submit_scan_and_geometry(
                Path(root["path"]), auto_analyze=True
            )
            return json_response(
                {"root": root, "job": self.repo.get_job(job_id)},
                status=HTTPStatus.ACCEPTED,
            )

        if path == "/api/jobs/analyze-geometry":
            recompute = (
                _require_bool(body["recompute"], "recompute")
                if "recompute" in body
                else False
            )
            force_split = (
                _require_bool(body["force_split"], "force_split")
                if "force_split" in body
                else False
            )
            job_id = self.job_runner.submit_geometry_analysis(
                recompute=recompute,
                force_split=force_split,
            )
            return json_response(
                {"job": self.repo.get_job(job_id)}, status=HTTPStatus.ACCEPTED
            )

        if path == "/api/ai/settings":
            existing = load_ai_settings(self.repo).model_dump()
            merged = {**existing, **body}
            if body.get("clear_external_api_key") is True:
                merged["external_api_key"] = ""
            elif "external_api_key" not in body or body["external_api_key"] is None:
                merged["external_api_key"] = existing["external_api_key"]
            merged.pop("clear_external_api_key", None)
            merged.pop("has_external_api_key", None)
            updated = AiRuntimeSettings.model_validate(merged)
            save_ai_settings(self.repo, updated)
            running, port = self.job_runner.get_llama_server_info()
            return json_response(
                get_runtime_status(
                    self.paths,
                    self.repo,
                    no_ai_flag=self.no_ai,
                    server_running=running,
                    server_port=port,
                )
            )

        if path == "/api/ai/download":
            settings = load_ai_settings(self.repo)
            backend = str(body.get("backend") or settings.backend).strip().lower()
            model_profile = (
                str(body.get("model_profile") or settings.model_profile).strip().lower()
            )
            if backend not in VALID_BACKENDS:
                raise ValueError(
                    f"Invalid backend {backend!r}; expected one of {VALID_BACKENDS}"
                )
            if model_profile not in VALID_MODEL_PROFILES:
                raise ValueError(
                    f"Invalid model_profile {model_profile!r}; expected one of {VALID_MODEL_PROFILES}"
                )
            force = _require_bool(body["force"], "force") if "force" in body else False
            job_id = self.job_runner.submit_ai_download(
                backend=backend,
                model_profile=model_profile,
                force=force,
            )
            return json_response(
                {"job": self.repo.get_job(job_id)}, status=HTTPStatus.ACCEPTED
            )

        if path == "/api/jobs/analyze-ai":
            reanalyze = (
                _require_bool(body["reanalyze"], "reanalyze")
                if "reanalyze" in body
                else False
            )
            endpoint_url = body.get("endpoint_url")
            if endpoint_url is not None:
                endpoint_url = (
                    validate_http_url(str(endpoint_url), allow_empty=True) or None
                )
            model_name = body.get("model_name")
            if model_name is not None:
                model_name = str(model_name).strip() or None
            threshold = None
            if body.get("confidence_threshold") is not None:
                threshold = _require_float(
                    body["confidence_threshold"], "confidence_threshold"
                )
                if threshold < 0.0 or threshold > 1.0:
                    raise ValueError("confidence_threshold must be in [0.0, 1.0]")
            corner_zoom = (
                _require_bool(body["corner_zoom"], "corner_zoom")
                if "corner_zoom" in body
                else None
            )
            job_id = self.job_runner.submit_vlm_analysis(
                reanalyze=reanalyze,
                endpoint_url=endpoint_url,
                model_name=model_name,
                confidence_threshold=threshold,
                corner_zoom=corner_zoom,
            )
            return json_response(
                {"job": self.repo.get_job(job_id)}, status=HTTPStatus.ACCEPTED
            )

        if m := _RE_JOB_CANCEL.match(path):
            job_id = int(m.group(1))
            job = self.job_runner.cancel_job(job_id)
            if job is None:
                raise LookupError(f"Job {job_id} not found")
            return json_response({"job": job})

        if path == "/api/frames/batch":
            return self._handle_batch_frames(body)

        if path == "/api/crop/settings":
            aspect_mode = str(body.get("aspect_mode", "keep")).strip()
            if aspect_mode not in _VALID_CROP_ASPECT_MODES:
                raise ValueError(
                    f"Invalid aspect_mode {aspect_mode!r}; expected one of {sorted(_VALID_CROP_ASPECT_MODES)}"
                )
            self.repo.set_setting("crop_settings", {"aspect_mode": aspect_mode})
            return json_response({"aspect_mode": aspect_mode})

        if path == "/api/export/settings":
            saved = self.repo.get_setting("export_settings", {})
            if not isinstance(saved, dict):
                saved = {}
            if "destination_path" in body:
                raw_dest = body["destination_path"]
                if raw_dest is None:
                    dest = ""
                elif isinstance(raw_dest, str):
                    dest = raw_dest.strip()
                else:
                    raise ValueError("'destination_path' must be a string")
            else:
                dest = str(saved.get("destination_path") or "").strip()
            raw_prof = (
                body.get("profile") if isinstance(body.get("profile"), dict) else body
            )
            merged_prof = {
                **(saved.get("profile") or {}),
                **{k: v for k, v in raw_prof.items() if k != "destination_path"},
            }
            req_folder_org = raw_prof.get("folder_organization")
            if (
                isinstance(req_folder_org, str)
                and req_folder_org in PRESET_FOLDER_TEMPLATES
            ):
                if "dated_template" not in raw_prof:
                    merged_prof.pop("dated_template", None)
                if "undated_template" not in raw_prof:
                    merged_prof.pop("undated_template", None)
            # Never persist transient "selection" as the default scope across sessions.
            if merged_prof.get("scope") == "selection":
                prev_scope = (saved.get("profile") or {}).get("scope")
                merged_prof["scope"] = (
                    prev_scope
                    if prev_scope and prev_scope != "selection"
                    else "approved"
                )
            profile = ExportProfile.model_validate(merged_prof)
            self.repo.set_setting(
                "export_settings",
                {"destination_path": dest, "profile": profile.model_dump()},
            )
            return json_response(
                {
                    "destination_path": dest,
                    "profile": profile.model_dump(),
                    "capabilities": get_export_capabilities(),
                }
            )

        if path == "/api/export/preview":
            dest_raw = str(body.get("destination_path") or "").strip()
            if not dest_raw:
                raise ValueError("'destination_path' is required")
            raw_prof = (
                body.get("profile") if isinstance(body.get("profile"), dict) else body
            )
            profile = ExportProfile.model_validate(raw_prof)
            frame_ids = body.get("frame_ids")
            if frame_ids is not None:
                frame_ids = _require_int_list(frame_ids, "frame_ids")
            root_id = (
                _require_int(body["root_id"], "root_id")
                if body.get("root_id") is not None
                else None
            )
            folder = str(body["folder"]) if body.get("folder") is not None else None
            limit = max(1, min(25, _require_int(body.get("limit", 8), "limit")))
            return json_response(
                preview_export_paths(
                    self.repo,
                    dest_raw,
                    profile,
                    frame_ids=frame_ids,
                    root_id=root_id,
                    folder=folder,
                    limit=limit,
                )
            )

        if path == "/api/exports":
            dest_raw = str(body.get("destination_path") or "").strip()
            if not dest_raw:
                raise ValueError("'destination_path' is required")
            raw_prof = (
                body.get("profile") if isinstance(body.get("profile"), dict) else body
            )
            profile = ExportProfile.model_validate(raw_prof)
            frame_ids = body.get("frame_ids")
            if frame_ids is not None:
                frame_ids = _require_int_list(frame_ids, "frame_ids")
            root_id = (
                _require_int(body["root_id"], "root_id")
                if body.get("root_id") is not None
                else None
            )
            folder = str(body["folder"]) if body.get("folder") is not None else None
            workers = (
                _validate_workers(body["workers"])
                if body.get("workers") is not None
                else None
            )

            saved_existing = self.repo.get_setting("export_settings", {})
            saved_prof = dict(profile.model_dump())
            if saved_prof.get("scope") == "selection":
                prev_scope = (
                    (saved_existing.get("profile") or {}).get("scope")
                    if isinstance(saved_existing, dict)
                    else None
                )
                saved_prof["scope"] = (
                    prev_scope
                    if prev_scope and prev_scope != "selection"
                    else "approved"
                )
            self.repo.set_setting(
                "export_settings",
                {"destination_path": dest_raw, "profile": saved_prof},
            )
            run_id, skipped_offline = create_export_run_with_stats(
                repo=self.repo,
                destination_dir=dest_raw,
                profile=profile,
                frame_ids=frame_ids,
                root_id=root_id,
                folder=folder,
            )
            job_id = self.job_runner.submit_export_run(
                run_id,
                workers=workers,
                skipped_offline_count=skipped_offline,
            )
            warning = (
                f"Skipped {skipped_offline} frame(s) from offline source folder(s)."
                if skipped_offline > 0
                else None
            )
            return json_response(
                {
                    "run": self.repo.get_export_run(run_id),
                    "job": self.repo.get_job(job_id),
                    "skipped_offline_count": skipped_offline,
                    "warning": warning,
                },
                status=HTTPStatus.ACCEPTED,
            )

        if m := _RE_EXPORT_RETRY.match(path):
            run_id = int(m.group(1))
            workers = (
                _validate_workers(body["workers"])
                if body.get("workers") is not None
                else None
            )
            job_id = self.job_runner.submit_export_retry(run_id, workers=workers)
            return json_response(
                {
                    "run": self.repo.get_export_run(run_id),
                    "job": self.repo.get_job(job_id),
                },
                status=HTTPStatus.ACCEPTED,
            )

        if m := _RE_SOURCE_FRAMES.match(path):
            return self._handle_source_frames(int(m.group(1)), body)

        raise LookupError(f"Unknown API endpoint: {path}")

    def _handle_patch(self, path: str, raw_body: bytes) -> ApiResponse:
        m = _RE_FRAME_ID.match(path)
        if not m:
            raise LookupError(f"Unknown API endpoint: {path}")
        frame_id = int(m.group(1))
        existing = self.repo.get_frame_detail(frame_id)
        if existing is None:
            raise LookupError(f"Frame {frame_id} not found")

        body = _parse_json_body(raw_body)
        updates: dict[str, Any] = {}

        # Crop box update (validate bounds consistently together)
        if any(k in body for k in ("crop_x", "crop_y", "crop_w", "crop_h")):
            cx = _validate_unit_float(body.get("crop_x", existing["crop_x"]), "crop_x")
            cy = _validate_unit_float(body.get("crop_y", existing["crop_y"]), "crop_y")
            cw = _validate_unit_float(body.get("crop_w", existing["crop_w"]), "crop_w")
            ch = _validate_unit_float(body.get("crop_h", existing["crop_h"]), "crop_h")
            if cw < 0.02 or ch < 0.02:
                raise ValueError("crop_w and crop_h must be at least 0.02")
            if cx + cw > 1.0:
                cx = round(min(cx, 0.98), 6)
                cw = round(max(0.02, 1.0 - cx), 6)
            if cy + ch > 1.0:
                cy = round(min(cy, 0.98), 6)
                ch = round(max(0.02, 1.0 - cy), 6)
            updates["crop_x"] = cx
            updates["crop_y"] = cy
            updates["crop_w"] = cw
            updates["crop_h"] = ch

        if "deskew_deg" in body:
            deskew = _require_float(body["deskew_deg"], "deskew_deg")
            if deskew < -15.0 or deskew > 15.0:
                raise ValueError("deskew_deg must be within [-15.0, 15.0]")
            updates["deskew_deg"] = round(deskew, 3)

        if "rotation_deg" in body:
            rot = _require_int(body["rotation_deg"], "rotation_deg")
            if rot not in _VALID_ROTATIONS:
                raise ValueError("rotation_deg must be one of 0, 90, 180, 270")
            updates["rotation_deg"] = rot

        if "is_bw" in body:
            updates["is_bw"] = 1 if _require_bool(body["is_bw"], "is_bw") else 0

        if "is_uninverted_neg" in body:
            updates["is_uninverted_neg"] = (
                1
                if _require_bool(body["is_uninverted_neg"], "is_uninverted_neg")
                else 0
            )

        if "recipe" in body:
            raw_recipe = body["recipe"]
            if not isinstance(raw_recipe, dict):
                raise ValueError("recipe must be an object")
            merged = {**existing["recipe"], **raw_recipe}
            validated_recipe = FrameRecipe.model_validate(merged)
            updates["recipe_json"] = validated_recipe.model_dump_json()

        if "date_iso" in body:
            raw_date = body["date_iso"]
            if raw_date is None or str(raw_date).strip() == "":
                updates["date_iso"] = None
                updates["date_source"] = body.get("date_source", "none")
                updates["date_ambiguous"] = 0
            else:
                updates["date_iso"] = _validate_iso_date(str(raw_date))
                updates["date_source"] = body.get("date_source", "manual")
                updates["date_ambiguous"] = (
                    (
                        1
                        if _require_bool(body["date_ambiguous"], "date_ambiguous")
                        else 0
                    )
                    if "date_ambiguous" in body
                    else 0
                )

        if "date_source" in body and "date_source" not in updates:
            ds = str(body["date_source"])
            if ds not in _VALID_DATE_SOURCES:
                raise ValueError(f"Invalid date_source: {ds!r}")
            updates["date_source"] = ds

        if "date_ambiguous" in body and "date_ambiguous" not in updates:
            updates["date_ambiguous"] = (
                1 if _require_bool(body["date_ambiguous"], "date_ambiguous") else 0
            )

        if (
            "date_source" in updates
            and updates["date_source"] not in _VALID_DATE_SOURCES
        ):
            raise ValueError(f"Invalid date_source: {updates['date_source']!r}")

        if "status" in body:
            st = str(body["status"])
            if st not in _VALID_STATUSES:
                raise ValueError(f"Invalid status: {st!r}")
            updates["status"] = st

        if "clear_needs_review" in body and _require_bool(
            body["clear_needs_review"], "clear_needs_review"
        ):
            updates["needs_review"] = 0
            updates["review_reasons_json"] = "[]"
        elif "needs_review" in body:
            updates["needs_review"] = (
                1 if _require_bool(body["needs_review"], "needs_review") else 0
            )

        updated = self.repo.update_frame(frame_id, updates)
        if updated is None:
            raise LookupError(f"Frame {frame_id} not found")
        invalidate_thumbnail(self.paths, frame_id)
        return json_response(updated)

    def _handle_delete(self, path: str) -> ApiResponse:
        if m := _RE_ROOT_ID.match(path):
            root_id = int(m.group(1))
            removed = self.repo.delete_root(root_id)
            if removed is None:
                raise LookupError(f"Root {root_id} not found")
            invalidate_thumbnails(self.paths, removed["frame_ids"], evict_state=True)
            previews_root = self.paths.previews_dir.resolve()
            for rel_p in removed["preview_rel_paths"]:
                try:
                    candidate = (self.paths.data_dir / rel_p).resolve()
                    if candidate.is_relative_to(previews_root) and candidate.is_file():
                        candidate.unlink(missing_ok=True)
                except OSError:
                    pass
            self.proxy_cache.evict_sources(removed.get("source_file_ids", []))
            return json_response(
                {
                    "deleted_root_id": root_id,
                    "path": removed["path"],
                    "removed_frames": len(removed["frame_ids"]),
                }
            )

        m = _RE_FRAME_ID.match(path)
        if not m:
            raise LookupError(f"Unknown API endpoint: {path}")
        frame_id = int(m.group(1))
        source_file_id, remaining = self.repo.delete_virtual_frame(frame_id)
        invalidate_thumbnail(self.paths, frame_id, evict_state=True)
        invalidate_thumbnails(self.paths, [int(r["id"]) for r in remaining])
        return json_response(
            {
                "deleted_frame_id": frame_id,
                "source_file_id": source_file_id,
                "remaining_frames": remaining,
            }
        )

    def _handle_batch_frames(self, body: dict[str, Any]) -> ApiResponse:
        action = str(body.get("action") or "").strip().lower()
        if not action:
            raise ValueError("'action' is required")

        frame_ids = body.get("frame_ids")
        if frame_ids is not None:
            frame_ids = _require_int_list(frame_ids, "frame_ids")

        root_id = (
            _require_int(body["root_id"], "root_id")
            if body.get("root_id") is not None
            else None
        )
        folder = str(body["folder"]) if body.get("folder") is not None else None
        exact_folder = (
            _require_bool(body["exact_folder"], "exact_folder")
            if "exact_folder" in body
            else True
        )

        target_ids = self.repo.resolve_batch_frame_ids(
            frame_ids=frame_ids,
            root_id=root_id,
            folder=folder,
            exact_folder=exact_folder,
        )
        if not target_ids:
            return json_response({"updated_count": 0, "frame_ids": []})

        affected_ids: list[int] = []
        if action in ("approve", "reject", "pending"):
            st = (
                "approved"
                if action == "approve"
                else ("rejected" if action == "reject" else "pending")
            )
            clear_review = (
                _require_bool(body["clear_needs_review"], "clear_needs_review")
                if "clear_needs_review" in body
                else (action == "approve")
            )
            affected_ids = self.repo.batch_update_frames(
                target_ids,
                status=st,
                clear_needs_review=clear_review,
            )
        elif action == "clear_review":
            affected_ids = self.repo.batch_update_frames(
                target_ids, clear_needs_review=True
            )
        elif action == "rotate":
            if body.get("rotation_deg") is not None:
                rot = _require_int(body["rotation_deg"], "rotation_deg")
                if rot not in _VALID_ROTATIONS:
                    raise ValueError("rotation_deg must be one of 0, 90, 180, 270")
                affected_ids = self.repo.batch_update_frames(
                    target_ids, rotation_deg=rot
                )
            else:
                delta = (
                    _require_int(body["delta_deg"], "delta_deg")
                    if "delta_deg" in body
                    else 90
                )
                if delta % 90 != 0:
                    raise ValueError("delta_deg must be a multiple of 90")
                affected_ids = self.repo.batch_update_frames(
                    target_ids, delta_rotation_deg=delta
                )
        elif action == "apply_recipe":
            recipe_json: str
            if body.get("source_frame_id") is not None:
                src_frame_id = _require_int(body["source_frame_id"], "source_frame_id")
                src_frame = self.repo.get_frame_detail(src_frame_id)
                if src_frame is None:
                    raise LookupError(f"Source frame {src_frame_id} not found")
                recipe_json = FrameRecipe.model_validate(
                    src_frame["recipe"]
                ).model_dump_json()
            elif isinstance(body.get("recipe"), dict):
                recipe_json = FrameRecipe.model_validate(
                    body["recipe"]
                ).model_dump_json()
            else:
                raise ValueError(
                    "'recipe' or 'source_frame_id' is required for apply_recipe"
                )
            affected_ids = self.repo.batch_update_frames(
                target_ids, recipe_json=recipe_json
            )
        elif action in ("propagate_date", "assign_date"):
            date_iso: str | None = None
            if body.get("source_frame_id") is not None:
                src_frame_id = _require_int(body["source_frame_id"], "source_frame_id")
                src_frame = self.repo.get_frame_detail(src_frame_id)
                if src_frame is None:
                    raise LookupError(f"Source frame {src_frame_id} not found")
                raw_date = src_frame["date_iso"]
                if not raw_date:
                    raise ValueError(
                        "Source frame does not have a date_iso to propagate"
                    )
                date_iso = _validate_iso_date(str(raw_date))
                default_source = "roll_propagated"
            elif "date_iso" in body:
                raw_date = body["date_iso"]
                if raw_date is None or str(raw_date).strip() == "":
                    date_iso = None
                    default_source = "none"
                else:
                    date_iso = _validate_iso_date(str(raw_date))
                    default_source = (
                        "roll_propagated"
                        if (folder is not None or action == "propagate_date")
                        else "manual"
                    )
            else:
                raise ValueError("'date_iso' or 'source_frame_id' is required")

            date_source = str(body.get("date_source") or default_source)
            if date_source not in _VALID_DATE_SOURCES:
                raise ValueError(f"Invalid date_source: {date_source!r}")
            only_undated = (
                _require_bool(body["only_undated"], "only_undated")
                if "only_undated" in body
                else False
            )
            affected_ids = self.repo.batch_update_frames(
                target_ids,
                date_iso=date_iso,
                set_date=True,
                date_source=date_source,
                date_ambiguous=False,
                only_undated=only_undated,
            )
        else:
            raise ValueError(f"Unsupported batch action: {action!r}")

        invalidate_thumbnails(self.paths, affected_ids)
        return json_response(
            {"updated_count": len(affected_ids), "frame_ids": affected_ids}
        )

    def _handle_source_frames(
        self, source_id: int, body: dict[str, Any]
    ) -> ApiResponse:
        src = self.repo.get_source_info(source_id)
        if src is None:
            raise LookupError(f"Source file {source_id} not found")

        proxy_rel = src["proxy_rel_path"]
        proxy_abs = (self.paths.data_dir / str(proxy_rel)) if proxy_rel else None
        arr = self.proxy_cache.get_source_image(
            source_id, proxy_abs, Path(str(src["abs_path_norm"]))
        )
        icc_raw = src["icc_bytes"]
        icc_bytes = bytes(icc_raw) if icc_raw is not None else None

        action = str(body.get("action") or "add").strip().lower()
        if action == "auto_resplit":
            old_ids = self.repo.get_source_frame_ids(source_id)
            force_split = (
                _require_bool(body["force_split"], "force_split")
                if "force_split" in body
                else True
            )
            geom_res = analyze_image_geometry(arr, force_split=force_split)
            payloads: list[FrameAnalysisPayload] = []
            for fg in geom_res.frames:
                state = detect_image_state(arr, fg, icc_bytes=icc_bytes)
                recipe = FrameRecipe(invert_negative=state.is_uninverted_neg)
                reasons = tuple(
                    dict.fromkeys([*fg.review_reasons, *state.review_reasons])
                )
                payloads.append(
                    FrameAnalysisPayload(
                        frame_index=fg.frame_index,
                        crop_x=fg.crop_x,
                        crop_y=fg.crop_y,
                        crop_w=fg.crop_w,
                        crop_h=fg.crop_h,
                        deskew_deg=fg.deskew_deg,
                        crop_confidence=fg.crop_confidence,
                        is_bw=state.is_bw,
                        is_uninverted_neg=state.is_uninverted_neg,
                        recipe_json=recipe.model_dump_json(),
                        needs_review=fg.needs_review or bool(reasons),
                        review_reasons=reasons,
                    )
                )
            applied = self.repo.apply_geometry_analysis(
                source_id,
                is_multiframe=geom_res.is_multiframe,
                frames=payloads,
            )
            if not applied:
                if self.repo.get_source_info(source_id) is None:
                    raise LookupError(f"Source file {source_id} not found")
                raise ValueError(f"Source file {source_id} is not active")
            new_ids = self.repo.get_source_frame_ids(source_id)
            invalidate_thumbnails(self.paths, list({*old_ids, *new_ids}))
            if not new_ids:
                raise LookupError(f"Source file {source_id} not found")
            first_detail = self.repo.get_frame_detail(new_ids[0])
            if first_detail is None:
                raise LookupError(f"Source file {source_id} not found")
            return json_response(
                {
                    "source_file_id": source_id,
                    "is_multiframe": geom_res.is_multiframe,
                    "frames": first_detail["siblings"],
                }
            )

        if action != "add":
            raise ValueError(f"Unsupported source frames action: {action!r}")

        cx = _validate_unit_float(body.get("crop_x", 0.25), "crop_x")
        cy = _validate_unit_float(body.get("crop_y", 0.25), "crop_y")
        cw = _validate_unit_float(body.get("crop_w", 0.4), "crop_w")
        ch = _validate_unit_float(body.get("crop_h", 0.4), "crop_h")
        if cw < 0.02 or ch < 0.02:
            raise ValueError("crop_w and crop_h must be at least 0.02")
        if cx + cw > 1.0:
            cx = round(min(cx, 0.98), 6)
            cw = round(max(0.02, 1.0 - cx), 6)
        if cy + ch > 1.0:
            cy = round(min(cy, 0.98), 6)
            ch = round(max(0.02, 1.0 - cy), 6)

        deskew = _require_float(body.get("deskew_deg", 0.0), "deskew_deg")
        if deskew < -15.0 or deskew > 15.0:
            raise ValueError("deskew_deg must be within [-15.0, 15.0]")
        rot = _require_int(body.get("rotation_deg", 0), "rotation_deg")
        if rot not in _VALID_ROTATIONS:
            raise ValueError("rotation_deg must be one of 0, 90, 180, 270")

        fg = FrameGeometry(
            frame_index=0,
            crop_x=cx,
            crop_y=cy,
            crop_w=cw,
            crop_h=ch,
            deskew_deg=round(deskew, 3),
            rotation_deg=rot,
        )
        state = detect_image_state(arr, fg, icc_bytes=icc_bytes)
        recipe = FrameRecipe(invert_negative=state.is_uninverted_neg)

        detail = self.repo.add_virtual_frame(
            source_id,
            crop_x=cx,
            crop_y=cy,
            crop_w=cw,
            crop_h=ch,
            deskew_deg=round(deskew, 3),
            rotation_deg=rot,
            is_bw=state.is_bw,
            is_uninverted_neg=state.is_uninverted_neg,
            recipe_json=recipe.model_dump_json(),
        )
        invalidate_thumbnails(self.paths, [int(s["id"]) for s in detail["siblings"]])
        return json_response(
            {
                "frame": detail,
                "frames": detail["siblings"],
            },
            status=HTTPStatus.CREATED,
        )
