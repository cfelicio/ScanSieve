"""Managed llama.cpp runtime configuration, installation status, and download orchestrator."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from scansieve.ai.downloader import (
    _USER_AGENT,
    compute_sha256,
    download_file_with_resume,
    extract_runtime_archive,
    format_mb,
    validate_http_url,
)
from scansieve.ai.manifest import (
    MODEL_PROFILES,
    VALID_BACKENDS,
    VALID_MODEL_PROFILES,
    ArchiveSpec,
    ModelProfileSpec,
    RuntimeBinarySpec,
    detect_hardware_capabilities,
    get_model_profile,
    get_runtime_spec,
)
from scansieve.ai.server import (
    LlamaServerManager,
    VisionEndpointConfig,
    find_free_loopback_port,
)
from scansieve.config import AppPaths, get_app_paths
from scansieve.db.repository import CatalogRepository

AI_SETTINGS_KEY = "ai_runtime"
logger = logging.getLogger(__name__)

__all__ = [
    "AI_SETTINGS_KEY",
    "AiRuntimeSettings",
    "InstalledRuntimeInfo",
    "LlamaServerManager",
    "VisionEndpointConfig",
    "_USER_AGENT",
    "compute_sha256",
    "detect_installed_model_profiles",
    "download_file_with_resume",
    "download_runtime_and_model",
    "extract_runtime_archive",
    "find_free_loopback_port",
    "find_installed_binary",
    "get_installed_runtime_info",
    "get_runtime_status",
    "load_ai_settings",
    "save_ai_settings",
    "validate_http_url",
]


class AiRuntimeSettings(BaseModel):
    """Persisted AI runtime configuration stored in SQLite settings table."""

    mode: Literal["managed", "external", "disabled"] = "managed"
    backend: Literal["auto", "cuda", "vulkan", "metal", "cpu"] = "auto"
    model_profile: str = "default"
    external_base_url: str = ""
    external_model: str = ""
    external_api_key: str = ""
    confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    corner_zoom: bool = True
    date_format: Literal["auto", "YY_MM_DD", "MM_DD_YY", "DD_MM_YY"] = "auto"
    gpu_layers: int = Field(default=99, ge=0, le=999)
    ctx_size: int = Field(default=4096, ge=1024, le=32768)
    parallel_slots: int = Field(default=1, ge=1, le=8)
    idle_timeout_s: int = Field(default=120, ge=10, le=3600)
    setup_wizard_completed: bool = False

    @field_validator("model_profile")
    @classmethod
    def _validate_model_profile(cls, value: str) -> str:
        clean = value.strip().lower()
        if clean not in VALID_MODEL_PROFILES:
            raise ValueError(
                f"Invalid model_profile {value!r}; expected one of {VALID_MODEL_PROFILES}"
            )
        return clean

    @field_validator("external_base_url")
    @classmethod
    def _validate_external_base_url(cls, value: str) -> str:
        return validate_http_url(value, allow_empty=True)


@dataclass(frozen=True, slots=True)
class InstalledRuntimeInfo:
    """Metadata describing the locally installed llama-server and VLM model files."""

    installed: bool
    binary_installed: bool
    model_installed: bool
    binary_path: str | None
    model_path: str | None
    mmproj_path: str | None
    release_tag: str | None
    backend: str | None
    model_profile: str | None
    installed_at: str | None
    installed_profiles: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_ai_settings(repo: CatalogRepository) -> AiRuntimeSettings:
    """Load persisted AI settings from SQLite, falling back safely if corrupted."""
    raw = repo.get_setting(AI_SETTINGS_KEY)
    if raw is None:
        return AiRuntimeSettings()
    if not isinstance(raw, dict):
        logger.warning(
            "Corrupt %s setting (expected object, got %s); disabling AI",
            AI_SETTINGS_KEY,
            type(raw).__name__,
        )
        return AiRuntimeSettings(mode="disabled")
    try:
        return AiRuntimeSettings.model_validate(raw)
    except Exception as exc:
        raw_mode = raw.get("mode")
        safe_mode: Literal["managed", "external", "disabled"] = (
            raw_mode if raw_mode in ("managed", "external", "disabled") else "disabled"
        )
        logger.warning(
            "Corrupt %s setting (%s); falling back with mode=%s",
            AI_SETTINGS_KEY,
            exc,
            safe_mode,
        )
        return AiRuntimeSettings(mode=safe_mode)


def save_ai_settings(
    repo: CatalogRepository, settings: AiRuntimeSettings
) -> AiRuntimeSettings:
    """Validate and persist AI settings to SQLite."""
    repo.set_setting(AI_SETTINGS_KEY, settings.model_dump())
    return settings


def _installed_manifest_path(paths: AppPaths) -> Path:
    return paths.runtime_dir / "installed.json"


def _server_executable_name(os_name: str | None = None) -> str:
    resolved_os = os_name or ("windows" if sys.platform == "win32" else "posix")
    return "llama-server.exe" if resolved_os == "windows" else "llama-server"


def find_installed_binary(paths: AppPaths) -> Path | None:
    """Locate llama-server executable inside data/runtime/bin/."""
    exe_name = _server_executable_name()
    direct = paths.runtime_bin_dir / exe_name
    if direct.is_file():
        return direct
    for candidate in paths.runtime_bin_dir.rglob(exe_name):
        if candidate.is_file():
            return candidate
    return None


def detect_installed_model_profiles(paths: AppPaths) -> list[str]:
    """Return profile IDs whose complete GGUF + mmproj files are present in data/runtime/models/."""
    found: list[str] = []
    if not paths.runtime_models_dir.is_dir():
        return found
    for profile_id in VALID_MODEL_PROFILES:
        spec = MODEL_PROFILES[profile_id]
        model_path = paths.runtime_models_dir / spec.model_file.filename
        mmproj_path = paths.runtime_models_dir / spec.mmproj_file.filename
        if (
            model_path.is_file()
            and mmproj_path.is_file()
            and model_path.stat().st_size > 0
            and mmproj_path.stat().st_size > 0
        ):
            found.append(profile_id)
    return found


def _read_installed_manifest(paths: AppPaths) -> dict[str, Any]:
    manifest_file = _installed_manifest_path(paths)
    if not manifest_file.is_file():
        return {}
    try:
        loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_installed_runtime_info(
    paths: AppPaths,
    *,
    profile_id: str | None = None,
) -> InstalledRuntimeInfo:
    """Inspect data/runtime/ to determine whether binary and model files are present."""
    meta = _read_installed_manifest(paths)
    installed_profiles = tuple(detect_installed_model_profiles(paths))

    bin_path = find_installed_binary(paths)
    target_profile_id = (
        profile_id
        or meta.get("model_profile")
        or (installed_profiles[0] if installed_profiles else "default")
    )
    try:
        profile = get_model_profile(str(target_profile_id))
        model_path = paths.runtime_models_dir / profile.model_file.filename
        mmproj_path = paths.runtime_models_dir / profile.mmproj_file.filename
        model_ok = (
            model_path.is_file()
            and mmproj_path.is_file()
            and model_path.stat().st_size > 0
            and mmproj_path.stat().st_size > 0
        )
        if model_ok and (
            str(meta.get("model_profile") or "").strip().lower() == profile.id
        ):
            recorded_model_size = meta.get("model_size_bytes")
            recorded_mmproj_size = meta.get("mmproj_size_bytes")
            if (
                isinstance(recorded_model_size, int)
                and model_path.stat().st_size != recorded_model_size
            ):
                model_ok = False
            if (
                isinstance(recorded_mmproj_size, int)
                and mmproj_path.stat().st_size != recorded_mmproj_size
            ):
                model_ok = False
    except ValueError:
        model_path = None
        mmproj_path = None
        model_ok = False

    binary_ok = bin_path is not None and bin_path.is_file()
    return InstalledRuntimeInfo(
        installed=binary_ok and model_ok,
        binary_installed=binary_ok,
        model_installed=model_ok,
        binary_path=str(bin_path) if binary_ok else None,
        model_path=str(model_path)
        if (model_path is not None and model_path.is_file())
        else None,
        mmproj_path=str(mmproj_path)
        if (mmproj_path is not None and mmproj_path.is_file())
        else None,
        release_tag=meta.get("release_tag"),
        backend=meta.get("backend"),
        model_profile=str(target_profile_id) if model_ok else meta.get("model_profile"),
        installed_at=meta.get("installed_at"),
        installed_profiles=installed_profiles,
    )


def get_runtime_status(
    paths: AppPaths,
    repo: CatalogRepository | None = None,
    *,
    no_ai_flag: bool = False,
    server_running: bool = False,
    server_port: int | None = None,
) -> dict[str, Any]:
    """Build combined hardware, installation, and settings payload for CLI & Web UI."""
    hw = detect_hardware_capabilities()
    if repo is not None and repo.get_setting(AI_SETTINGS_KEY) is None:
        bin_ok = find_installed_binary(paths) is not None
        on_disk_profiles = detect_installed_model_profiles(paths)
        if bin_ok and on_disk_profiles:
            meta = _read_installed_manifest(paths)
            meta_profile = str(meta.get("model_profile") or "").strip().lower()
            adopted_profile = (
                meta_profile
                if meta_profile in on_disk_profiles
                else on_disk_profiles[0]
            )
            meta_backend = str(meta.get("backend") or "auto").strip().lower()
            adopted_backend = meta_backend if meta_backend in VALID_BACKENDS else "auto"
            settings = AiRuntimeSettings(
                backend=adopted_backend,  # type: ignore[arg-type]
                model_profile=adopted_profile,
                setup_wizard_completed=True,
            )
        else:
            settings = AiRuntimeSettings()
    else:
        settings = load_ai_settings(repo) if repo is not None else AiRuntimeSettings()

    installed = get_installed_runtime_info(paths, profile_id=settings.model_profile)
    effective_mode = "disabled" if no_ai_flag else settings.mode
    settings_public = settings.model_dump()
    has_external_api_key = bool(settings_public.pop("external_api_key", ""))
    settings_public["has_external_api_key"] = has_external_api_key
    return {
        "hardware": hw.to_dict(),
        "installed": installed.to_dict(),
        "settings": settings_public,
        "no_ai": no_ai_flag or settings.mode == "disabled",
        "effective_mode": effective_mode,
        "server": {
            "running": server_running,
            "port": server_port,
        },
    }


def download_runtime_and_model(
    *,
    paths: AppPaths | None = None,
    backend: str = "auto",
    model_profile: str = "default",
    job_id: int | None = None,
    repo: CatalogRepository | None = None,
    force: bool = False,
    os_name: str | None = None,
    arch: str | None = None,
) -> InstalledRuntimeInfo:
    """Download and verify llama-server runtime + VLM GGUF + mmproj into data/runtime/."""
    app_paths = paths or get_app_paths()
    app_paths.ensure_dirs()
    app_paths.runtime_tmp_dir.mkdir(parents=True, exist_ok=True)

    catalog_repo = repo or CatalogRepository(app_paths.db_path)
    runtime_spec: RuntimeBinarySpec = get_runtime_spec(
        backend, os_name=os_name, arch=arch
    )
    model_spec: ModelProfileSpec = get_model_profile(model_profile)

    archives: list[ArchiveSpec] = [
        runtime_spec.archive,
        *runtime_spec.companion_archives,
    ]
    total_bytes = runtime_spec.total_size_bytes + model_spec.total_size_bytes
    total_mb = max(1, total_bytes // (1024 * 1024))

    if job_id is None:
        job_id = catalog_repo.create_job(
            "ai_download",
            total_items=total_mb,
            message=f"Downloading {runtime_spec.id} + {model_spec.id}",
        )
    else:
        catalog_repo.update_job(
            job_id,
            status="running",
            total_items=total_mb,
            completed_items=0,
            message=f"Preparing download ({runtime_spec.id}, {model_spec.id})",
        )

    completed_offset = 0
    last_db_push = 0.0

    def make_progress_cb(
        label: str, expected_item_bytes: int
    ) -> Callable[[int, int], None]:
        def _cb(item_done: int, item_total: int) -> None:
            nonlocal last_db_push
            now = time.monotonic()
            denom = item_total or expected_item_bytes or 1
            if item_done < denom and (now - last_db_push) < 0.5:
                return
            last_db_push = now
            overall_done = completed_offset + item_done
            done_mb = min(total_mb, overall_done // (1024 * 1024))
            pct = min(100, int((overall_done / max(1, total_bytes)) * 100))
            catalog_repo.update_job(
                job_id,
                completed_items=done_mb,
                message=f"Downloading {label}: {format_mb(item_done)} / {format_mb(denom)} ({pct}%)",
            )

        return _cb

    try:
        for arc in archives:
            arc_dest = app_paths.runtime_tmp_dir / arc.filename
            download_file_with_resume(
                arc.url,
                arc_dest,
                expected_sha256=arc.sha256,
                expected_size=arc.size_bytes,
                progress_cb=make_progress_cb(arc.filename, arc.size_bytes),
                force=force,
            )
            completed_offset += arc.size_bytes
            catalog_repo.update_job(
                job_id,
                completed_items=min(total_mb, completed_offset // (1024 * 1024)),
                message=f"Extracting {arc.filename}...",
            )
            try:
                extract_runtime_archive(
                    arc_dest,
                    app_paths.runtime_bin_dir,
                    staging_root=app_paths.runtime_tmp_dir,
                )
            finally:
                arc_dest.unlink(missing_ok=True)

        bin_path = app_paths.runtime_bin_dir / runtime_spec.executable_name
        if not bin_path.is_file():
            found = find_installed_binary(app_paths)
            if found is None:
                raise RuntimeError(
                    f"Extracted archive did not contain {runtime_spec.executable_name} in {app_paths.runtime_bin_dir}"
                )
            bin_path = found

        model_dest = app_paths.runtime_models_dir / model_spec.model_file.filename
        mmproj_dest = app_paths.runtime_models_dir / model_spec.mmproj_file.filename

        for mf, dest in (
            (model_spec.model_file, model_dest),
            (model_spec.mmproj_file, mmproj_dest),
        ):
            download_file_with_resume(
                mf.url,
                dest,
                expected_sha256=mf.sha256,
                expected_size=mf.size_bytes,
                progress_cb=make_progress_cb(mf.filename, mf.size_bytes),
                force=force,
            )
            completed_offset += mf.size_bytes

        installed_at = datetime.now(UTC).isoformat(timespec="seconds")
        manifest_payload = {
            "release_tag": runtime_spec.release_tag,
            "runtime_id": runtime_spec.id,
            "backend": runtime_spec.backend,
            "model_profile": model_spec.id,
            "binary_path": str(bin_path),
            "model_path": str(model_dest),
            "mmproj_path": str(mmproj_dest),
            "model_size_bytes": model_spec.model_file.size_bytes,
            "mmproj_size_bytes": model_spec.mmproj_file.size_bytes,
            "installed_at": installed_at,
        }
        manifest_path = _installed_manifest_path(app_paths)
        manifest_tmp = manifest_path.with_name(
            f".{manifest_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        manifest_tmp.write_text(
            json.dumps(manifest_payload, indent=2), encoding="utf-8"
        )
        manifest_tmp.replace(manifest_path)

        current_settings = load_ai_settings(catalog_repo)
        updated_settings = current_settings.model_copy(
            update={
                "backend": backend
                if backend in ("auto", "cuda", "vulkan", "metal", "cpu")
                else runtime_spec.backend,
                "model_profile": model_spec.id,
                "setup_wizard_completed": True,
            }
        )
        save_ai_settings(catalog_repo, updated_settings)

        catalog_repo.finish_job(
            job_id,
            status="completed",
            completed_items=total_mb,
            failed_items=0,
            message=f"Installed {runtime_spec.id} ({runtime_spec.release_tag}) + {model_spec.name}",
        )
        return get_installed_runtime_info(app_paths, profile_id=model_spec.id)
    except Exception as exc:
        catalog_repo.finish_job(
            job_id,
            status="failed",
            completed_items=min(total_mb, completed_offset // (1024 * 1024)),
            failed_items=1,
            message=f"{type(exc).__name__}: {exc}",
        )
        raise
