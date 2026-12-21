"""Runtime configuration and portable path helpers for ScanSieve."""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".nef", ".tif", ".tiff"})

PREVIEW_JPEG_MAX_EDGE = 1600
PREVIEW_JPEG_QUALITY = 88
PROXY_MAX_EDGE = 1200
THUMB_MAX_EDGE = 400
THUMB_JPEG_QUALITY = 84
DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 8420
_FALLBACK_RAM_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB conservative fallback
_MIN_TASK_MEM_BYTES = 64 * 1024 * 1024  # 64 MiB floor per worker


def default_worker_count() -> int:
    """Return bounded worker count for high-core CPUs without thrashing disk I/O."""
    cpu_fn = getattr(os, "process_cpu_count", None) or os.cpu_count
    return min(cpu_fn() or 4, 16)


def format_duration_short(seconds: float) -> str:
    """Format a duration in seconds as compact human-readable text (e.g. '42s', '3m 05s', '1h 12m')."""
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hours, rem_m = divmod(mins, 60)
    return f"{hours}h {rem_m:02d}m"


def get_total_system_memory_bytes() -> int:
    """Return total physical RAM in bytes, or a conservative fallback if unavailable."""
    try:
        if os.name == "nt":

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys)
        elif (
            hasattr(os, "sysconf")
            and "SC_PHYS_PAGES" in os.sysconf_names
            and "SC_PAGE_SIZE" in os.sysconf_names
        ):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages * page_size)
    except (OSError, ValueError, AttributeError):
        pass
    return _FALLBACK_RAM_BYTES


def get_worker_memory_budget_bytes() -> int:
    """Return memory budget for parallel image workers (env override or ~50% of RAM)."""
    env_mb = os.environ.get("SCANSIEVE_MEMORY_BUDGET_MB", "").strip()
    if env_mb:
        try:
            mb = int(env_mb)
            if mb >= 128:
                return mb * 1024 * 1024
        except ValueError:
            pass
    return max(512 * 1024 * 1024, get_total_system_memory_bytes() // 2)


def estimate_image_worker_bytes(
    width: int | None,
    height: int | None,
    *,
    bit_depth: int | None = 16,
    channels: int | None = 3,
    stage: str = "export",
) -> int:
    """Estimate peak working-set RAM for one worker processing an image of given dimensions."""
    w = max(1, int(width or 2000))
    h = max(1, int(height or 2000))
    ch = max(1, int(channels or 3))
    bytes_per_sample = 2 if (bit_depth or 16) > 8 else 1
    raw_bytes = w * h * ch * bytes_per_sample
    # Multiplier covers decoded array + float32 working copy + geometry/recipe/staging buffers
    if stage == "export":
        f32_bytes = w * h * 3 * 4
        est = raw_bytes + 3 * f32_bytes + _MIN_TASK_MEM_BYTES
    elif stage == "scan":
        est = 3 * raw_bytes + _MIN_TASK_MEM_BYTES
    else:  # geometry
        est = 2 * raw_bytes + _MIN_TASK_MEM_BYTES
    return max(_MIN_TASK_MEM_BYTES, int(est))


def cap_workers_for_memory(
    requested_workers: int,
    per_task_bytes: int,
    *,
    budget_bytes: int | None = None,
) -> int:
    """Clamp worker count to fit within the configured memory budget (always >= 1)."""
    req = max(1, int(requested_workers))
    budget = (
        get_worker_memory_budget_bytes()
        if budget_bytes is None
        else max(_MIN_TASK_MEM_BYTES, int(budget_bytes))
    )
    est = max(_MIN_TASK_MEM_BYTES, int(per_task_bytes))
    return max(1, min(req, budget // est))


@dataclass(frozen=True, slots=True)
class AppPaths:
    """Portable filesystem layout rooted inside ``data_dir``."""

    data_dir: Path

    @property
    def db_path(self) -> Path:
        return self.data_dir / "catalog.db"

    @property
    def previews_dir(self) -> Path:
        return self.data_dir / "previews"

    @property
    def proxy_dir(self) -> Path:
        return self.previews_dir / "proxy"

    @property
    def thumbs_dir(self) -> Path:
        return self.previews_dir / "thumbs"

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir / "runtime"

    @property
    def runtime_bin_dir(self) -> Path:
        return self.runtime_dir / "bin"

    @property
    def runtime_models_dir(self) -> Path:
        return self.runtime_dir / "models"

    @property
    def runtime_tmp_dir(self) -> Path:
        return self.runtime_dir / "tmp"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def llama_log_path(self) -> Path:
        return self.logs_dir / "llama-server.log"

    def ensure_dirs(self) -> None:
        """Create required mutable directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.previews_dir.mkdir(parents=True, exist_ok=True)
        self.proxy_dir.mkdir(parents=True, exist_ok=True)
        self.thumbs_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_bin_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_models_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_tmp_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


def get_app_paths(data_dir: Path | str | None = None) -> AppPaths:
    """Resolve portable data directory, honoring SCANSIEVE_DATA_DIR if set."""
    if data_dir is not None:
        base = Path(data_dir).expanduser()
    elif env_dir := os.environ.get("SCANSIEVE_DATA_DIR", "").strip():
        base = Path(env_dir).expanduser()
    elif getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent / "data"
    else:
        base = Path.cwd() / "data"
    return AppPaths(data_dir=base.resolve())
