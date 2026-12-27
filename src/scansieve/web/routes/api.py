"""REST API router for the ScanSieve loopback HTTP server."""

from __future__ import annotations

import logging
import re
from http import HTTPStatus
from pathlib import Path
from urllib.parse import parse_qs

from pydantic import ValidationError

from scansieve.config import AppPaths
from scansieve.db.repository import CatalogRepository
from scansieve.web.cache import ProxyMemoryCache, invalidate_thumbnails
from scansieve.web.fs import create_directory, filesystem_roots, list_directory
from scansieve.web.jobs import BackgroundJobRunner, JobNotCancellableError
from scansieve.web.routes._ai import _AiRoutesMixin
from scansieve.web.routes._common import (
    _VALID_CROP_ASPECT_MODES,
    ApiResponse,
    _first,
    _parse_int_param,
    _parse_json_body,
    _require_bool,
    error_response,
    json_response,
)
from scansieve.web.routes._exports import _ExportsRoutesMixin
from scansieve.web.routes._frames import _FramesRoutesMixin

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

logger = logging.getLogger(__name__)

__all__ = ["ApiResponse", "ApiRouter", "error_response", "json_response"]


class ApiRouter(_FramesRoutesMixin, _ExportsRoutesMixin, _AiRoutesMixin):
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
            return self._get_ai_status()

        if path == "/api/export/settings":
            return self._get_export_settings()

        if path == "/api/exports":
            return self._get_exports(qs)

        if m := _RE_EXPORT_ID.match(path):
            return self._get_export_run(int(m.group(1)), qs)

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
            return self._get_frames(qs)

        if m := _RE_FRAME_ID.match(path):
            return self._get_frame_detail(int(m.group(1)))

        if m := _RE_FRAME_THUMB.match(path):
            return self._get_frame_thumb(int(m.group(1)), qs)

        if m := _RE_FRAME_RENDER.match(path):
            return self._get_frame_render(int(m.group(1)), qs)

        if m := _RE_SOURCE_PREVIEW.match(path):
            return self._get_source_preview(int(m.group(1)))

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
            return self._post_ai_settings(body)

        if path == "/api/ai/download":
            return self._post_ai_download(body)

        if path == "/api/jobs/analyze-ai":
            return self._post_analyze_ai(body)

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
            return self._post_export_settings(body)

        if path == "/api/export/preview":
            return self._post_export_preview(body)

        if path == "/api/exports":
            return self._post_exports(body)

        if m := _RE_EXPORT_RETRY.match(path):
            return self._post_export_retry(int(m.group(1)), body)

        if m := _RE_SOURCE_FRAMES.match(path):
            return self._handle_source_frames(int(m.group(1)), body)

        raise LookupError(f"Unknown API endpoint: {path}")

    def _handle_patch(self, path: str, raw_body: bytes) -> ApiResponse:
        m = _RE_FRAME_ID.match(path)
        if not m:
            raise LookupError(f"Unknown API endpoint: {path}")
        return self._patch_frame(int(m.group(1)), raw_body)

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
        return self._delete_frame(int(m.group(1)))
