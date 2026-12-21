"""Cross-platform local filesystem root and directory listing helpers for the UI folder picker."""

from __future__ import annotations

import os
from pathlib import Path
from string import ascii_uppercase
from typing import Any

from scansieve.config import SUPPORTED_EXTENSIONS

_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def filesystem_roots() -> list[dict[str, str]]:
    """Return browsable filesystem roots (Home directory plus drive letters or '/')."""
    items: list[dict[str, str]] = []
    if os.name == "nt":
        try:
            import ctypes

            drives_mask = ctypes.windll.kernel32.GetLogicalDrives()
            for i in range(26):
                if drives_mask & (1 << i):
                    drive_str = f"{chr(65 + i)}:\\"
                    items.append({"name": drive_str, "path": drive_str})
        except Exception:
            for letter in ascii_uppercase:
                drive_str = f"{letter}:\\"
                if Path(drive_str).exists():
                    items.append({"name": drive_str, "path": drive_str})
    else:
        items.append({"name": "/", "path": "/"})

    try:
        home = Path.home()
        home_str = str(home)
        if all(item["path"] != home_str for item in items):
            label = f"Home ({home.name})" if home.name else "Home"
            items.insert(0, {"name": label, "path": home_str})
    except Exception:
        pass

    return items


def list_directory(raw_path: str | Path | None = None) -> dict[str, Any]:
    """List subdirectories of an existing directory along with parent path and scan file count."""
    if raw_path is None or not str(raw_path).strip():
        target = Path.home()
    else:
        target = Path(str(raw_path).strip()).expanduser()

    target_str = str(target)
    if not os.path.isdir(target_str):
        try:
            target_str = str(target.resolve())
        except OSError:
            pass

    if not os.path.isdir(target_str):
        raise ValueError(f"Path must point to an existing directory: {raw_path!r}")

    subdirs: list[dict[str, str]] = []
    scan_file_count = 0
    try:
        with os.scandir(target_str) as entries:
            for entry in entries:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        subdirs.append({"name": entry.name, "path": entry.path})
                    elif entry.is_file(follow_symlinks=False):
                        if (
                            not entry.name.startswith("._")
                            and Path(entry.name).suffix.lower() in SUPPORTED_EXTENSIONS
                        ):
                            scan_file_count += 1
                except OSError:
                    continue
    except OSError as exc:
        raise ValueError(f"Cannot list directory ({type(exc).__name__})") from exc

    subdirs.sort(key=lambda item: item["name"].casefold())
    target_path = Path(target_str)
    parent_path = target_path.parent
    parent_str = str(parent_path) if parent_path != target_path else None

    return {
        "path": target_str,
        "parent": parent_str,
        "items": subdirs,
        "scan_file_count": scan_file_count,
    }


def create_directory(parent_path: str | Path, folder_name: str) -> dict[str, str]:
    """Create a single new subdirectory inside an existing parent directory."""
    raw_parent = str(parent_path or "").strip()
    if not raw_parent:
        raise ValueError("Parent path is required")
    clean_name = str(folder_name or "").strip()
    if (
        not clean_name
        or clean_name in (".", "..")
        or "/" in clean_name
        or "\\" in clean_name
    ):
        raise ValueError("Folder name must be a single valid directory name")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in clean_name):
        raise ValueError("Folder name contains control characters")
    if any(ch in clean_name for ch in '<>:"|?*'):
        raise ValueError("Folder name contains invalid characters")
    if clean_name.endswith((".", " ")):
        raise ValueError("Folder name must not end with a dot or space")
    stem_upper = clean_name.split(".", 1)[0].rstrip(". ").upper()
    if stem_upper in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Folder name {clean_name!r} is reserved on Windows")

    parent = Path(raw_parent).expanduser()
    if not parent.is_dir():
        raise ValueError("Parent path must be an existing directory")

    new_dir = (parent / clean_name).resolve()
    if new_dir.parent != parent.resolve():
        raise ValueError("Invalid folder path")
    new_dir.mkdir(parents=False, exist_ok=True)
    return {"name": new_dir.name, "path": str(new_dir)}
