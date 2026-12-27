"""Export settings, preview, launch, and retry route handlers."""

from __future__ import annotations

import logging
from http import HTTPStatus
from typing import Any

from pydantic import ValidationError

from scansieve.export.profile import ExportProfile, PRESET_FOLDER_TEMPLATES
from scansieve.export.runner import (
    create_export_run_with_stats,
    preview_export_paths,
)
from scansieve.export.writer import get_export_capabilities
from scansieve.web.routes._common import (
    ApiResponse,
    _first,
    _parse_int_param,
    _require_int,
    _require_int_list,
    _validate_workers,
    json_response,
)

logger = logging.getLogger(__name__)


class _ExportsRoutesMixin:
    """Export configuration and run endpoints mixed into ``ApiRouter``."""

    repo: Any
    job_runner: Any

    def _get_export_settings(self) -> ApiResponse:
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

    def _get_exports(self, qs: dict[str, list[str]]) -> ApiResponse:
        raw_limit = _parse_int_param(_first(qs, "limit"), default=20)
        limit = 20 if raw_limit is None else max(1, min(100, raw_limit))
        return json_response({"runs": self.repo.list_export_runs(limit=limit)})

    def _get_export_run(self, run_id: int, qs: dict[str, list[str]]) -> ApiResponse:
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

    def _post_export_settings(self, body: dict[str, Any]) -> ApiResponse:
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
                prev_scope if prev_scope and prev_scope != "selection" else "approved"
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

    def _post_export_preview(self, body: dict[str, Any]) -> ApiResponse:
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

    def _post_exports(self, body: dict[str, Any]) -> ApiResponse:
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
                prev_scope if prev_scope and prev_scope != "selection" else "approved"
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

    def _post_export_retry(self, run_id: int, body: dict[str, Any]) -> ApiResponse:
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
