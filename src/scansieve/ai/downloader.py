"""Resumable SHA256-verified file downloader and safe runtime archive extractor."""

from __future__ import annotations

import hashlib
import http.client
import logging
import os
import re
import shutil
import stat
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scansieve import __version__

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


def format_mb(num_bytes: int) -> str:
    """Format byte counts in megabytes with one decimal place."""
    return f"{num_bytes / (1024 * 1024):.1f} MB"
