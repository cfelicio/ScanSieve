"""Managed llama.cpp runtime downloader, SHA256 verifier, and process supervisor."""

from __future__ import annotations

import atexit
import hashlib
import http.client
import json
import logging
import os
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import weakref
import zipfile
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from scansieve import __version__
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
from scansieve.config import AppPaths, get_app_paths
from scansieve.db.repository import CatalogRepository

AI_SETTINGS_KEY = "ai_runtime"
_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks
_MAX_EXTRACTED_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB safety cap
_RE_CONTENT_RANGE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_USER_AGENT = f"ScanSieve/{__version__}"
logger = logging.getLogger(__name__)


def validate_http_url(url: str, *, allow_empty: bool = False) -> str:
    """Validate that an AI endpoint URL uses strictly http:// or https:// with a hostname."""
    clean = str(url).strip()
    if not clean:
        if allow_empty:
            return ""
        raise ValueError("Endpoint URL must not be empty")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in clean):
        raise ValueError(
            "Invalid endpoint URL: control characters and whitespace are not allowed"
        )
    parsed = urllib.parse.urlparse(clean)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"Invalid endpoint URL {clean!r}: only http:// and https:// URLs with a hostname are allowed"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            "Invalid endpoint URL: embedded credentials (user:pass@) are not allowed"
        )
    return clean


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
class VisionEndpointConfig:
    """Resolved OpenAI-compatible vision endpoint target."""

    base_url: str
    model_name: str
    api_key: str | None = None
    timeout_s: float = 120.0
    is_managed: bool = True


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
        # Fresh catalog DB with pre-existing data/runtime/: auto-adopt installed binary & model profile
        # in memory without mutating SQLite during a read-only status query.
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


def compute_sha256(path: Path) -> str:
    """Compute lowercase hex SHA256 digest of a file using 1 MiB buffered reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def _verify_file_integrity(
    path: Path,
    *,
    expected_sha256: str | None,
    expected_size: int | None,
) -> bool:
    if not path.is_file():
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    if expected_sha256:
        return compute_sha256(path) == expected_sha256.lower()
    return True


def _parse_content_range(header: str | None) -> tuple[int, int, int | None] | None:
    if not header:
        return None
    m = _RE_CONTENT_RANGE.match(header.strip())
    if not m:
        return None
    start = int(m.group(1))
    end = int(m.group(2))
    total = None if m.group(3) == "*" else int(m.group(3))
    if end < start:
        return None
    if total is not None and end >= total:
        return None
    return start, end, total


def download_file_with_resume(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
    max_retries: int = 3,
    timeout_s: float = 60.0,
    force: bool = False,
) -> Path:
    """Download a file atomically via .part temp file with Range resume, retries, and SHA256 check."""
    url = validate_http_url(url)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if not force and dest_path.is_file():
        if _verify_file_integrity(
            dest_path, expected_sha256=expected_sha256, expected_size=expected_size
        ):
            total = dest_path.stat().st_size
            if progress_cb is not None:
                progress_cb(total, total)
            return dest_path

    part_path = dest_path.with_name(f".{dest_path.name}.part")
    if force:
        part_path.unlink(missing_ok=True)

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
            if expected_size is not None and existing_bytes > expected_size:
                part_path.unlink(missing_ok=True)
                existing_bytes = 0

            if (
                expected_size is not None
                and existing_bytes == expected_size
                and existing_bytes > 0
            ):
                if _verify_file_integrity(
                    part_path,
                    expected_sha256=expected_sha256,
                    expected_size=expected_size,
                ):
                    break
                logger.warning(
                    "Existing partial download %s failed verification; restarting",
                    part_path.name,
                )
                part_path.unlink(missing_ok=True)
                existing_bytes = 0

            headers = {"User-Agent": _USER_AGENT}
            if existing_bytes > 0:
                headers["Range"] = f"bytes={existing_bytes}-"

            req = urllib.request.Request(url, headers=headers)
            try:
                resp = urllib.request.urlopen(req, timeout=timeout_s)
            except urllib.error.HTTPError as http_err:
                if http_err.code == 416 and existing_bytes > 0:
                    http_err.close()
                    part_path.unlink(missing_ok=True)
                    existing_bytes = 0
                    req = urllib.request.Request(
                        url, headers={"User-Agent": _USER_AGENT}
                    )
                    resp = urllib.request.urlopen(req, timeout=timeout_s)
                else:
                    raise

            with resp:
                status_code = getattr(resp, "status", 200)
                append_mode = False
                if status_code == 206 and existing_bytes > 0:
                    cr = _parse_content_range(resp.headers.get("Content-Range"))
                    if (
                        cr is None
                        or cr[0] != existing_bytes
                        or (
                            expected_size is not None
                            and cr[2] is not None
                            and cr[2] != expected_size
                        )
                    ):
                        part_path.unlink(missing_ok=True)
                        raise OSError(
                            f"Invalid Content-Range header on resume for {dest_path.name}: "
                            f"{resp.headers.get('Content-Range')!r}"
                        )
                    append_mode = True
                else:
                    existing_bytes = 0

                content_len_hdr = resp.headers.get("Content-Length")
                content_len = (
                    int(content_len_hdr)
                    if content_len_hdr and content_len_hdr.isdigit()
                    else None
                )
                total_bytes = expected_size or (
                    (existing_bytes + content_len) if content_len is not None else 0
                )

                bytes_done = existing_bytes
                last_report = time.monotonic()
                if progress_cb is not None:
                    progress_cb(bytes_done, total_bytes)

                mode = "ab" if append_mode else "wb"
                with part_path.open(mode) as out_fh:
                    while True:
                        chunk = resp.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        out_fh.write(chunk)
                        bytes_done += len(chunk)
                        now = time.monotonic()
                        if progress_cb is not None and (now - last_report >= 0.25):
                            progress_cb(bytes_done, total_bytes)
                            last_report = now

                if progress_cb is not None:
                    progress_cb(bytes_done, max(total_bytes, bytes_done))
            break
        except urllib.error.HTTPError as exc:
            last_exc = exc
            code = exc.code
            exc.close()
            if 400 <= code < 500 and code not in (408, 429):
                raise RuntimeError(
                    f"Download failed with HTTP {code} for {url}: {exc.reason}"
                ) from exc
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Download failed after {max_retries + 1} attempts for {url}: {exc}"
                ) from exc
            time.sleep(min(4.0, 2.0**attempt))
        except (
            urllib.error.URLError,
            http.client.IncompleteRead,
            TimeoutError,
            ConnectionError,
            OSError,
        ) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Download failed after {max_retries + 1} attempts for {url}: {exc}"
                ) from exc
            time.sleep(min(4.0, 2.0**attempt))
    else:  # pragma: no cover
        raise RuntimeError(f"Download failed for {url}: {last_exc}")

    if not part_path.is_file():
        raise RuntimeError(f"Downloaded temp file missing for {url}")

    if expected_size is not None:
        actual_size = part_path.stat().st_size
        if actual_size != expected_size:
            part_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded size mismatch for {dest_path.name}: expected {expected_size} bytes, got {actual_size}"
            )

    if expected_sha256:
        actual_sha = compute_sha256(part_path)
        if actual_sha != expected_sha256.lower():
            part_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA256 verification failed for {dest_path.name}: "
                f"expected {expected_sha256.lower()}, got {actual_sha}"
            )

    part_path.replace(dest_path)
    return dest_path


def _is_safe_archive_member(member_name: str) -> bool:
    if not member_name or member_name.startswith(("/", "\\")):
        return False
    parts = Path(member_name).parts
    return ".." not in parts and ":" not in member_name


def _copy_stream_bounded(src: Any, dst: Any, *, total_written: int, limit: int) -> int:
    while True:
        chunk = src.read(_CHUNK_BYTES)
        if not chunk:
            break
        total_written += len(chunk)
        if total_written > limit:
            raise RuntimeError(
                f"Runtime archive exceeded maximum extracted size ({limit} bytes)"
            )
        dst.write(chunk)
    return total_written


def extract_runtime_archive(
    archive_path: Path, bin_dir: Path, *, staging_root: Path
) -> list[Path]:
    """Safely extract llama-server binary and shared libraries into bin_dir atomically."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    staging_root.mkdir(parents=True, exist_ok=True)

    extracted: list[Path] = []
    lower_name = archive_path.name.lower()
    with tempfile.TemporaryDirectory(prefix="extract_", dir=staging_root) as tmp_stage:
        stage_dir = Path(tmp_stage)
        stage_root = stage_dir.resolve()
        deferred_links: list[tuple[Path, Path]] = []
        total_written = 0

        if lower_name.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir() or not _is_safe_archive_member(info.filename):
                        continue
                    mode = info.external_attr >> 16
                    if stat.S_ISLNK(mode):
                        continue
                    rel = Path(info.filename)
                    target = (stage_dir / rel).resolve()
                    if target == stage_root or not target.is_relative_to(stage_root):
                        raise RuntimeError(f"Unsafe zip member path: {info.filename}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, target.open("wb") as dst:
                        total_written = _copy_stream_bounded(
                            src,
                            dst,
                            total_written=total_written,
                            limit=_MAX_EXTRACTED_BYTES,
                        )
        elif lower_name.endswith((".tar.gz", ".tgz")):
            with tarfile.open(archive_path, "r:gz") as tf:
                for member in tf.getmembers():
                    if not _is_safe_archive_member(member.name):
                        continue
                    if member.isdir():
                        continue
                    if not (member.isfile() or member.issym() or member.islnk()):
                        continue
                    target = (stage_dir / member.name).resolve()
                    if target == stage_root or not target.is_relative_to(stage_root):
                        raise RuntimeError(f"Unsafe tar member path: {member.name}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if member.issym() or member.islnk():
                        link_name = (member.linkname or "").strip()
                        if (
                            not link_name
                            or link_name.startswith(("/", "\\"))
                            or ":" in link_name
                            or Path(link_name).is_absolute()
                        ):
                            raise RuntimeError(
                                f"Unsafe tar link target: {member.name} -> {member.linkname}"
                            )
                        base_dir = target.parent if member.issym() else stage_root
                        resolved_link_target = (base_dir / link_name).resolve()
                        if (
                            resolved_link_target == stage_root
                            or not resolved_link_target.is_relative_to(stage_root)
                        ):
                            raise RuntimeError(
                                f"Unsafe tar link target: {member.name} -> {member.linkname}"
                            )
                        deferred_links.append((target, resolved_link_target))
                        continue
                    src_f = tf.extractfile(member)
                    if src_f is None:
                        continue
                    with src_f, target.open("wb") as dst:
                        total_written = _copy_stream_bounded(
                            src_f,
                            dst,
                            total_written=total_written,
                            limit=_MAX_EXTRACTED_BYTES,
                        )
        else:
            raise ValueError(f"Unsupported runtime archive format: {archive_path.name}")

        # Move extracted binaries & shared libraries directly into bin_dir so llama-server
        # finds all sibling DLLs/SOs/DYLIBs in the same directory.
        seen_names: dict[str, Path] = {}
        for src_file in sorted(stage_dir.rglob("*")):
            if not src_file.is_file():
                continue
            prev_src = seen_names.get(src_file.name)
            if prev_src is not None and prev_src != src_file:
                raise RuntimeError(
                    f"Archive basename collision while flattening runtime: {src_file.name}"
                )
            seen_names[src_file.name] = src_file
            dest_file = bin_dir / src_file.name
            tmp_dest = (
                bin_dir / f".{src_file.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            shutil.copy2(src_file, tmp_dest)
            tmp_dest.replace(dest_file)
            if os.name != "nt" and (
                src_file.name.startswith("llama-")
                or src_file.suffix in ("", ".so", ".dylib")
                or ".so." in src_file.name
            ):
                os.chmod(dest_file, 0o755)
            extracted.append(dest_file)

        if deferred_links:
            pending = list(deferred_links)
            while pending:
                remaining: list[tuple[Path, Path]] = []
                progressed = False
                for stage_link, resolved_target in pending:
                    dest_link = bin_dir / stage_link.name
                    dest_target = bin_dir / resolved_target.name
                    if dest_link == dest_target:
                        progressed = True
                        continue
                    if not dest_target.exists():
                        remaining.append((stage_link, resolved_target))
                        continue
                    tmp_link = (
                        bin_dir
                        / f".{stage_link.name}.{os.getpid()}.{threading.get_ident()}.link.tmp"
                    )
                    tmp_link.unlink(missing_ok=True)
                    try:
                        os.symlink(dest_target.name, tmp_link)
                        os.replace(tmp_link, dest_link)
                    except (OSError, NotImplementedError):
                        tmp_link.unlink(missing_ok=True)
                        shutil.copy2(dest_target, tmp_link)
                        tmp_link.replace(dest_link)
                    extracted.append(dest_link)
                    progressed = True
                if not progressed:
                    break
                pending = remaining

    return extracted


def _format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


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
                message=f"Downloading {label}: {_format_mb(item_done)} / {_format_mb(denom)} ({pct}%)",
            )

        return _cb

    try:
        # 1. Download & extract llama-server archive(s)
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

        # Verify llama-server binary exists after extraction
        bin_path = app_paths.runtime_bin_dir / runtime_spec.executable_name
        if not bin_path.is_file():
            found = find_installed_binary(app_paths)
            if found is None:
                raise RuntimeError(
                    f"Extracted archive did not contain {runtime_spec.executable_name} in {app_paths.runtime_bin_dir}"
                )
            bin_path = found

        # 2. Download VLM GGUF + mmproj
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

        # 3. Record installed manifest atomically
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

        # Persist chosen backend/model profile in settings (keep mode unless disabled)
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


def find_free_loopback_port() -> int:
    """Bind an ephemeral port on 127.0.0.1 and return it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tail_log(log_path: Path, max_lines: int = 25) -> str:
    if not log_path.is_file():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError:
        return ""


class LlamaServerManager:
    """Lifecycle supervisor for managed local llama-server bound strictly to 127.0.0.1."""

    def __init__(
        self,
        paths: AppPaths,
        *,
        backend: str = "auto",
        model_profile: str = "default",
        gpu_layers: int = 99,
        ctx_size: int = 4096,
        parallel_slots: int = 1,
        idle_timeout_s: float = 120.0,
        startup_timeout_s: float = 90.0,
    ) -> None:
        self.paths = paths
        self.backend = backend
        self.model_profile = model_profile
        self.gpu_layers = gpu_layers
        self.ctx_size = ctx_size
        self.parallel_slots = parallel_slots
        self.idle_timeout_s = idle_timeout_s
        self.startup_timeout_s = startup_timeout_s

        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._terminating_proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self._port: int | None = None
        self._last_used: float = 0.0
        self._in_flight: int = 0
        self._stopping: bool = False
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._atexit_registered = False
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None
        self._signals_installed = False

    @property
    def port(self) -> int | None:
        with self._lock:
            return self._port

    @property
    def is_running(self) -> bool:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            return (
                self._terminating_proc is not None
                and self._terminating_proc.poll() is None
            )

    @property
    def base_url(self) -> str:
        with self._lock:
            if self._port is None:
                raise RuntimeError("llama-server is not running")
            return f"http://127.0.0.1:{self._port}/v1"

    def touch(self) -> None:
        """Reset idle watchdog timestamp when a request starts or completes."""
        with self._lock:
            self._last_used = time.monotonic()

    @contextmanager
    def track_request(self) -> Any:
        """Keep the idle watchdog from killing llama-server while a request is in flight."""
        with self._lock:
            self._in_flight += 1
            self._last_used = time.monotonic()
        try:
            yield
        finally:
            with self._lock:
                self._in_flight = max(0, self._in_flight - 1)
                self._last_used = time.monotonic()

    def build_endpoint_config(
        self, *, timeout_s: float = 120.0
    ) -> VisionEndpointConfig:
        """Ensure server is running and return OpenAI-compatible VisionEndpointConfig."""
        self.start()
        self.touch()
        profile = get_model_profile(self.model_profile)
        return VisionEndpointConfig(
            base_url=self.base_url,
            model_name=profile.model_file.filename,
            api_key=None,
            timeout_s=timeout_s,
            is_managed=True,
        )

    def _resolve_command_and_env(self, port: int) -> tuple[list[str], dict[str, str]]:
        info = get_installed_runtime_info(self.paths, profile_id=self.model_profile)
        if not info.binary_installed or not info.binary_path:
            raise FileNotFoundError(
                "Managed llama-server binary is not installed. Run 'scansieve ai download' first."
            )
        if not info.model_installed or not info.model_path or not info.mmproj_path:
            raise FileNotFoundError(
                f"VLM model profile '{self.model_profile}' is not downloaded. Run 'scansieve ai download --model {self.model_profile}'."
            )

        explicit_backend = self.backend.strip().lower()
        resolved_backend = (
            (info.backend or "auto").lower()
            if explicit_backend == "auto"
            else explicit_backend
        )
        if resolved_backend == "auto":
            resolved_backend = detect_hardware_capabilities().recommended_backend
        ngl = 0 if resolved_backend == "cpu" else int(self.gpu_layers)

        cmd = [
            info.binary_path,
            "-m",
            info.model_path,
            "--mmproj",
            info.mmproj_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(self.ctx_size),
            "-np",
            str(self.parallel_slots),
            "-ngl",
            str(ngl),
            "--image-min-tokens",
            "1024",
            "--image-max-tokens",
            "2048",
        ]

        env = os.environ.copy()
        bin_dir = str(Path(info.binary_path).parent)
        if sys.platform == "win32":
            env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        elif sys.platform == "darwin":
            env["DYLD_LIBRARY_PATH"] = (
                bin_dir + os.pathsep + env.get("DYLD_LIBRARY_PATH", "")
            )
        else:
            env["LD_LIBRARY_PATH"] = (
                bin_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
            )
        return cmd, env

    def start(self) -> int:
        """Start llama-server if not already running and wait until /health returns 200."""
        prev_watchdog: threading.Thread | None = None
        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._port is not None
            ):
                self._last_used = time.monotonic()
                return self._port
            if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
                prev_watchdog = self._watchdog_thread
                self._watchdog_stop.set()

        if (
            prev_watchdog is not None
            and prev_watchdog is not threading.current_thread()
        ):
            prev_watchdog.join(timeout=2.0)

        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._port is not None
            ):
                self._last_used = time.monotonic()
                return self._port
            self._stopping = False
            self._watchdog_stop.clear()
            self.paths.ensure_dirs()
            port = find_free_loopback_port()
            cmd, env = self._resolve_command_and_env(port)

            log_path = self.paths.llama_log_path
            log_fh = log_path.open("ab")
            try:
                header = f"\n=== Starting llama-server on 127.0.0.1:{port} ({datetime.now(UTC).isoformat()}) ===\n"
                log_fh.write(header.encode("utf-8"))
                log_fh.flush()

                popen_kwargs: dict[str, Any] = {
                    "stdin": subprocess.DEVNULL,
                    "stdout": log_fh,
                    "stderr": subprocess.STDOUT,
                    "env": env,
                }
                if sys.platform == "win32":
                    popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                else:
                    popen_kwargs["start_new_session"] = True

                proc = subprocess.Popen(cmd, **popen_kwargs)
            except Exception:
                try:
                    log_fh.close()
                except OSError:
                    pass
                raise

            self._log_fh = log_fh
            self._proc = proc
            self._port = port
            self._last_used = time.monotonic()
            self._register_lifecycle_hooks()

        try:
            self._wait_for_health(port)
        except Exception:
            self.stop()
            raise

        self._start_watchdog()
        return port

    def _wait_for_health(self, port: int) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        last_err: str | None = None
        while time.monotonic() < deadline:
            with self._lock:
                stopping = self._stopping
                proc = self._proc
            if stopping or proc is None:
                raise RuntimeError("llama-server startup stopped")
            if proc.poll() is not None:
                tail = _tail_log(self.paths.llama_log_path)
                raise RuntimeError(
                    f"llama-server exited prematurely (code={proc.returncode}). Log tail:\n{tail}"
                )
            conn: http.client.HTTPConnection | None = None
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                resp.read()
                if resp.status == 200:
                    return
                last_err = f"HTTP {resp.status}"
            except (http.client.HTTPException, TimeoutError, OSError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            finally:
                if conn is not None:
                    conn.close()
            time.sleep(0.25)

        tail = _tail_log(self.paths.llama_log_path)
        raise TimeoutError(
            f"llama-server did not become healthy within {self.startup_timeout_s:.1f}s "
            f"(last check: {last_err or 'unknown'}). Log tail:\n{tail}"
        )

    def _start_watchdog(self) -> None:
        if self.idle_timeout_s <= 0:
            return
        with self._lock:
            self._watchdog_stop.clear()
            if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
                return

            def _watch() -> None:
                poll_s = min(5.0, max(0.25, self.idle_timeout_s / 4.0))
                while not self._watchdog_stop.wait(poll_s):
                    with self._lock:
                        if self._proc is None or self._proc.poll() is not None:
                            return
                        if self._in_flight > 0:
                            should_stop = False
                        else:
                            idle_for = time.monotonic() - self._last_used
                            should_stop = idle_for >= self.idle_timeout_s
                    if should_stop:
                        self.stop()
                        return

            self._watchdog_thread = threading.Thread(
                target=_watch,
                name="scansieve-llama-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

    def _register_lifecycle_hooks(self) -> None:
        if not self._atexit_registered:
            atexit.register(self.stop)
            self._atexit_registered = True

        if (
            not self._signals_installed
            and threading.current_thread() is threading.main_thread()
        ):
            self_ref = weakref.ref(self)
            prev_sigint = signal.getsignal(signal.SIGINT)
            prev_sigterm = (
                signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
            )

            def _handle_sig(signum: int, frame: Any) -> None:
                # Signal-safe: never acquire locks or call proc.wait() inside a signal handler.
                mgr = self_ref()
                if mgr is not None:
                    mgr._stopping = True
                prev = prev_sigint if signum == signal.SIGINT else prev_sigterm
                if callable(prev):
                    prev(signum, frame)
                elif prev == signal.SIG_DFL:
                    raise (
                        KeyboardInterrupt
                        if signum == signal.SIGINT
                        else SystemExit(128 + signum)
                    )

            self._prev_sigint = prev_sigint
            signal.signal(signal.SIGINT, _handle_sig)
            if hasattr(signal, "SIGTERM"):
                self._prev_sigterm = prev_sigterm
                signal.signal(signal.SIGTERM, _handle_sig)
            self._signals_installed = True

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
        try:
            if proc.poll() is not None:
                return
            if os.name != "nt":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except (ProcessLookupError, PermissionError, OSError):
                    proc.terminate()
            else:
                proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        proc.kill()
                else:
                    taskkill_bin = shutil.which("taskkill")
                    if taskkill_bin:
                        try:
                            subprocess.run(
                                [taskkill_bin, "/F", "/T", "/PID", str(proc.pid)],
                                capture_output=True,
                                timeout=3.0,
                                check=False,
                            )
                        except (OSError, subprocess.SubprocessError):
                            proc.kill()
                    if proc.poll() is None:
                        proc.kill()
                proc.wait(timeout=3.0)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def stop(self) -> None:
        """Terminate llama-server cleanly and release GPU VRAM."""
        self._watchdog_stop.set()
        with self._lock:
            self._stopping = True
            proc = self._proc
            self._proc = None
            self._port = None
            if proc is not None:
                self._terminating_proc = proc
            log_fh = self._log_fh
            self._log_fh = None
            watchdog = self._watchdog_thread
            self._watchdog_thread = None
            if self._atexit_registered:
                atexit.unregister(self.stop)
                self._atexit_registered = False

        try:
            if proc is not None:
                self._terminate_process_group(proc)
        finally:
            if proc is not None:
                with self._lock:
                    if self._terminating_proc is proc:
                        self._terminating_proc = None

        if log_fh is not None:
            try:
                log_fh.flush()
                log_fh.close()
            except OSError:
                pass

        if watchdog is not None and watchdog is not threading.current_thread():
            watchdog.join(timeout=2.0)

        if (
            self._signals_installed
            and threading.current_thread() is threading.main_thread()
        ):
            try:
                if self._prev_sigint is not None:
                    signal.signal(signal.SIGINT, self._prev_sigint)
                if hasattr(signal, "SIGTERM") and self._prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, self._prev_sigterm)
            except (ValueError, OSError):
                pass
            self._signals_installed = False

    def __enter__(self) -> LlamaServerManager:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
