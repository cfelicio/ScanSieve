"""Export profile configuration, output folder templating, and collision resolution."""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

FolderOrganizationMode = Literal["preserve", "preserve_by_date", "by_date", "custom"]

PRESET_FOLDER_TEMPLATES: dict[str, tuple[str, str]] = {
    "preserve": ("{rel_dir}/{stem}_f{frame:02d}", "{rel_dir}/{stem}"),
    "preserve_by_date": (
        "{rel_dir}/{year}/{year}-{month}/{stem}_f{frame:02d}",
        "{rel_dir}/Undated/{stem}",
    ),
    "by_date": (
        "{year}/{year}-{month}/{stem}_f{frame:02d}",
        "Undated/{rel_dir}/{stem}",
    ),
}

DEFAULT_FOLDER_ORGANIZATION: FolderOrganizationMode = "preserve"
DEFAULT_DATED_TEMPLATE, DEFAULT_UNDATED_TEMPLATE = PRESET_FOLDER_TEMPLATES[
    DEFAULT_FOLDER_ORGANIZATION
]

_INVALID_SEGMENT_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')
_ISO_DATE_RE = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?")


class ExportProfile(BaseModel):
    """Serializable configuration profile for an archival/viewing export run."""

    scope: Literal["approved", "non_rejected", "all", "selection"] = "approved"
    export_masters: bool = True
    master_mode: Literal["toned_master", "geometry_only_master"] = "toned_master"
    master_compression: Literal["zstd", "adobe_deflate", "lzw", "none"] = (
        "adobe_deflate"
    )

    export_viewing: bool = True
    viewing_format: Literal["jpeg", "avif", "webp"] = "jpeg"
    viewing_quality: int = Field(default=92, ge=1, le=100)
    viewing_max_edge: int | None = Field(default=None, ge=64, le=30000)

    folder_organization: FolderOrganizationMode = DEFAULT_FOLDER_ORGANIZATION
    dated_template: str = DEFAULT_DATED_TEMPLATE
    undated_template: str = DEFAULT_UNDATED_TEMPLATE
    omit_single_frame_suffix: bool = True
    masters_subdir: str = ""
    viewing_subdir: str = ""
    overwrite: bool = False
    record_source_provenance: bool = True

    @model_validator(mode="before")
    @classmethod
    def _resolve_folder_organization(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        raw_mode = out.get("folder_organization")
        has_dated = (
            "dated_template" in out and str(out.get("dated_template") or "").strip()
        )
        has_undated = (
            "undated_template" in out and str(out.get("undated_template") or "").strip()
        )

        if raw_mode is None:
            if has_dated or has_undated:
                d_val = str(
                    out.get("dated_template") or PRESET_FOLDER_TEMPLATES["by_date"][0]
                ).strip()
                u_val = str(
                    out.get("undated_template") or PRESET_FOLDER_TEMPLATES["by_date"][1]
                ).strip()
                matched = next(
                    (
                        k
                        for k, pair in PRESET_FOLDER_TEMPLATES.items()
                        if pair == (d_val, u_val)
                    ),
                    "custom",
                )
                out["folder_organization"] = matched
            else:
                out["folder_organization"] = DEFAULT_FOLDER_ORGANIZATION
                out["dated_template"] = DEFAULT_DATED_TEMPLATE
                out["undated_template"] = DEFAULT_UNDATED_TEMPLATE
            return out

        mode_str = str(raw_mode).strip().lower()
        if mode_str in PRESET_FOLDER_TEMPLATES:
            d_tpl, u_tpl = PRESET_FOLDER_TEMPLATES[mode_str]
            if (has_dated and str(out.get("dated_template")).strip() != d_tpl) or (
                has_undated and str(out.get("undated_template")).strip() != u_tpl
            ):
                raise ValueError(
                    f"Custom dated_template/undated_template cannot be combined with preset "
                    f"folder_organization={mode_str!r}; use folder_organization='custom'"
                )
            out["folder_organization"] = mode_str
            out["dated_template"] = d_tpl
            out["undated_template"] = u_tpl
        return out

    @field_validator("master_compression", mode="before")
    @classmethod
    def _normalize_compression(cls, value: object) -> object:
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm == "deflate":
                return "adobe_deflate"
            return norm
        return value

    @field_validator("viewing_format", mode="before")
    @classmethod
    def _normalize_viewing_format(cls, value: object) -> object:
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm == "jpg":
                return "jpeg"
            return norm
        return value

    @field_validator("dated_template", "undated_template", mode="before")
    @classmethod
    def _normalize_template(cls, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Output folder template must be a non-empty string")
        return value.strip()

    @field_validator("masters_subdir", "viewing_subdir", mode="before")
    @classmethod
    def _normalize_subdir(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value).strip().replace("\\", "/").strip("/")

    @model_validator(mode="after")
    def _check_outputs_enabled(self) -> ExportProfile:
        if not self.export_masters and not self.export_viewing:
            raise ValueError(
                "At least one of export_masters or export_viewing must be enabled"
            )
        return self


@dataclass(frozen=True, slots=True)
class PlannedExportPaths:
    """Resolved destination paths for a single frame inside an export run."""

    frame_id: int
    master_path: Path | None
    viewing_path: Path | None
    master_rel: str | None
    viewing_rel: str | None


def viewing_extension(viewing_format: str) -> str:
    """Return canonical file extension (without dot) for a viewing copy format."""
    fmt = viewing_format.strip().lower()
    if fmt in ("jpeg", "jpg"):
        return "jpg"
    if fmt == "avif":
        return "avif"
    if fmt == "webp":
        return "webp"
    raise ValueError(f"Unsupported viewing format: {viewing_format!r}")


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


def _sanitize_rel_segments(raw_path: str) -> list[str]:
    """Split a rendered template path into safe filesystem path segments."""
    normalized = raw_path.replace("\\", "/")
    parts: list[str] = []
    for seg in normalized.split("/"):
        clean = unicodedata.normalize("NFC", seg.strip())
        if not clean or clean in (".", ".."):
            continue
        clean = _INVALID_SEGMENT_CHARS.sub("_", clean)
        clean = clean.rstrip(". ")
        if clean:
            stem_upper = clean.split(".", 1)[0].rstrip(". ").upper()
            if stem_upper in _WINDOWS_RESERVED_NAMES:
                clean = f"_{clean}"
            parts.append(clean)
    return parts


def _parse_date_tokens(date_iso: str | None) -> tuple[str, str, str] | None:
    if not date_iso or not date_iso.strip():
        return None
    m = _ISO_DATE_RE.match(date_iso.strip())
    if not m:
        return None
    year = m.group(1)
    month = m.group(2) or "00"
    day = m.group(3) or "00"
    return year, month, day


def render_frame_stem_relpath(
    *,
    rel_path: str,
    frame_index: int,
    frame_count: int,
    is_multiframe: bool,
    date_iso: str | None,
    profile: ExportProfile,
    root_label: str | None = None,
) -> str:
    """Render the relative output path (without extension) for one virtual frame."""
    norm_rel = rel_path.replace("\\", "/").lstrip("/")
    rel_parent = norm_rel.rsplit("/", 1)[0] if "/" in norm_rel else ""
    filename = norm_rel.rsplit("/", 1)[-1]
    stem = Path(filename).stem or "frame"
    frame_num = int(frame_index) + 1
    include_frame_suffix = bool(
        is_multiframe or frame_count > 1 or not profile.omit_single_frame_suffix
    )
    frame_suffix = f"_f{frame_num:02d}" if include_frame_suffix else ""

    date_tokens = _parse_date_tokens(date_iso)
    if date_tokens is not None:
        year, month, day = date_tokens
        template = profile.dated_template
        if not include_frame_suffix:
            template = template.replace("_f{frame:02d}", "").replace("_f{frame}", "")
    else:
        year, month, day = "Undated", "00", "00"
        template = profile.undated_template
        if include_frame_suffix and "{frame" not in template:
            template = f"{template}{{frame_suffix}}"

    context = {
        "year": year,
        "month": month,
        "day": day,
        "stem": stem,
        "rel_dir": rel_parent,
        "frame": frame_num,
        "frame_index": int(frame_index),
        "frame_suffix": frame_suffix,
        "root_label": (root_label or "").strip(),
    }
    try:
        rendered = template.format(**context)
    except (KeyError, ValueError, IndexError, AttributeError) as exc:
        raise ValueError(f"Invalid export folder template {template!r}: {exc}") from exc

    segments = _sanitize_rel_segments(rendered)
    if not segments:
        segments = [f"{stem}{frame_suffix}"]
    return "/".join(segments)


def _norm_key(path: Path) -> str:
    return unicodedata.normalize(
        "NFC", os.path.normpath(str(path.resolve()))
    ).casefold()


def _safe_join(
    base_dir: Path, subdir: str, rel_no_ext: str, ext: str
) -> tuple[Path, str]:
    sub_parts = _sanitize_rel_segments(subdir)
    rel_parts = _sanitize_rel_segments(rel_no_ext)
    if not rel_parts:
        rel_parts = ["frame"]
    rel_parts[-1] = f"{rel_parts[-1]}.{ext}"
    combined_parts = [*sub_parts, *rel_parts]
    target = base_dir.joinpath(*combined_parts).resolve()
    resolved_base = base_dir.resolve()
    if not target.is_relative_to(resolved_base):
        raise ValueError(f"Export path escapes destination directory: {target}")
    return target, "/".join(combined_parts)


def plan_export_paths(
    destination_dir: Path,
    profile: ExportProfile,
    frame_records: list[dict[str, object]],
) -> list[PlannedExportPaths]:
    """Deterministically plan collision-safe output paths for all frames in an export run."""
    dest_root = destination_dir.resolve()
    view_ext = viewing_extension(profile.viewing_format)
    claimed_keys: set[str] = set()
    # Cache existing filenames per destination directory (1 scandir per folder instead of 2*N SMB stat calls)
    dir_existing_cache: dict[Path, set[str]] = {}

    def _exists_on_disk(candidate: Path) -> bool:
        parent = candidate.parent
        names = dir_existing_cache.get(parent)
        if names is None:
            names = set()
            try:
                if parent.is_dir():
                    with os.scandir(parent) as it:
                        for entry in it:
                            names.add(
                                unicodedata.normalize("NFC", entry.name).casefold()
                            )
            except OSError:
                pass
            dir_existing_cache[parent] = names
        key_name = unicodedata.normalize("NFC", candidate.name).casefold()
        return key_name in names

    planned: list[PlannedExportPaths] = []

    for rec in frame_records:
        frame_id = int(rec["id"])  # type: ignore[arg-type]
        base_rel = render_frame_stem_relpath(
            rel_path=str(rec["rel_path"]),
            frame_index=int(rec["frame_index"]),  # type: ignore[arg-type]
            frame_count=int(rec.get("frame_count", 1)),  # type: ignore[arg-type]
            is_multiframe=bool(rec.get("is_multiframe", False)),
            date_iso=str(rec["date_iso"]) if rec.get("date_iso") else None,
            profile=profile,
            root_label=str(rec["root_label"]) if rec.get("root_label") else None,
        )

        suffix_num = 1
        while True:
            cand_rel = base_rel if suffix_num == 1 else f"{base_rel}_{suffix_num}"
            master_path: Path | None = None
            master_rel: str | None = None
            viewing_path: Path | None = None
            viewing_rel: str | None = None

            if profile.export_masters:
                master_path, master_rel = _safe_join(
                    dest_root, profile.masters_subdir, cand_rel, "tif"
                )
            if profile.export_viewing:
                viewing_path, viewing_rel = _safe_join(
                    dest_root, profile.viewing_subdir, cand_rel, view_ext
                )

            collision = False
            for candidate in (master_path, viewing_path):
                if candidate is None:
                    continue
                key = _norm_key(candidate)
                if key in claimed_keys:
                    collision = True
                    break
                if not profile.overwrite and _exists_on_disk(candidate):
                    collision = True
                    break

            if not collision:
                if master_path is not None:
                    claimed_keys.add(_norm_key(master_path))
                if viewing_path is not None:
                    claimed_keys.add(_norm_key(viewing_path))
                for p in (master_path, viewing_path):
                    if p is not None and os.name == "nt" and len(str(p)) >= 260:
                        logger.warning(
                            "Export path length >= 260 chars on Windows: %s", p
                        )
                planned.append(
                    PlannedExportPaths(
                        frame_id=frame_id,
                        master_path=master_path,
                        viewing_path=viewing_path,
                        master_rel=master_rel,
                        viewing_rel=viewing_rel,
                    )
                )
                break
            suffix_num += 1

    return planned
