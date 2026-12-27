"""AI runtime status, settings, download, and VLM analysis route handlers."""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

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
from scansieve.web.routes._common import (
    ApiResponse,
    _require_bool,
    _require_float,
    json_response,
)


class _AiRoutesMixin:
    """AI runtime and VLM job endpoints mixed into ``ApiRouter``."""

    paths: Any
    repo: Any
    job_runner: Any
    no_ai: bool

    def _get_ai_status(self) -> ApiResponse:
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

    def _post_ai_settings(self, body: dict[str, Any]) -> ApiResponse:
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

    def _post_ai_download(self, body: dict[str, Any]) -> ApiResponse:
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

    def _post_analyze_ai(self, body: dict[str, Any]) -> ApiResponse:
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
