"""Runtime configuration and portable path helpers for ScanSieve."""

from __future__ import annotations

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


def default_worker_count() -> int:
    """Return bounded worker count for high-core CPUs without thrashing disk I/O."""
    return min(os.cpu_count() or 4, 16)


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
        self.logs_dir.mkdir(parents=True, exist_ok=True)


def get_app_paths(data_dir: Path | str | None = None) -> AppPaths:
    """Resolve portable data directory, honoring SCANSIEVE_DATA_DIR if set."""
    if data_dir is not None:
        base = Path(data_dir)
    elif env_dir := os.environ.get("SCANSIEVE_DATA_DIR"):
        base = Path(env_dir)
    elif getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent / "data"
    else:
        base = Path.cwd() / "data"
    return AppPaths(data_dir=base.resolve())
