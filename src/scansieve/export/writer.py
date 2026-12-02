"""16-bit archival TIFF and sRGB viewing copy writers with atomic temp-file writes."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import features

from scansieve.export.metadata import (
    FrameExportMetadata,
    append_tiff_exif_ifd,
    apply_exiftool_metadata,
    build_pillow_exif_bytes,
    build_software_string,
    build_xmp_packet,
    find_exiftool,
    format_exif_datetime,
)
from scansieve.export.profile import ExportProfile
from scansieve.imaging.color import _resize_max_edge, get_srgb_icc_bytes, to_srgb_uint8
from scansieve.imaging.geometry import FrameGeometry
from scansieve.imaging.loader import ICC_PROFILE_TAG, load_full_image
from scansieve.imaging.pipeline import (
    FrameRecipe,
    _from_float32_rgb,
    _to_float32_rgb,
    apply_geometry_f32,
    apply_recipe,
)


@dataclass(frozen=True, slots=True)
class ExportWriteResult:
    """Paths and sizes produced by exporting one virtual frame."""

    master_path: Path | None
    viewing_path: Path | None
    master_bytes: int = 0
    viewing_bytes: int = 0


def get_export_capabilities() -> dict[str, bool]:
    """Report supported viewing formats and metadata writer capabilities on this host."""
    return {
        "jpeg_supported": True,
        "webp_supported": bool(features.check("webp")),
        "avif_supported": bool(features.check("avif")),
        "littlecms2_supported": bool(features.check("littlecms2")),
        "exiftool_available": find_exiftool() is not None,
    }


def _tifffile_compression(compression: str) -> str | None:
    norm = compression.strip().lower()
    if norm == "none":
        return None
    if norm == "deflate":
        return "adobe_deflate"
    if norm in ("zstd", "adobe_deflate", "lzw"):
        return norm
    raise ValueError(f"Unsupported TIFF compression: {compression!r}")


def _staged_temp_path(dest: Path) -> Path:
    """Create a sibling temp path preserving the final extension (required by exiftool)."""
    suffix = dest.suffix or ".tmp"
    stem = dest.stem
    return dest.with_name(f".{stem}.{os.getpid()}.tmp{suffix}")


def _stage_archival_master_tiff(
    master_u16: np.ndarray,
    dest: Path,
    *,
    compression: str,
    icc_bytes: bytes | None,
    meta: FrameExportMetadata,
    exiftool_bin: str | None,
) -> tuple[Path, int]:
    if master_u16.dtype != np.uint16:
        raise TypeError(f"Archival master must be uint16, got {master_u16.dtype}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = _staged_temp_path(dest)
    software = build_software_string(meta.scanner_software)
    scan_dt_exif = format_exif_datetime(meta.scan_datetime, default_time="12:00:00")
    xmp_bytes = build_xmp_packet(meta)

    extra_tags: list[tuple[int, int | str, int, Any, bool]] = []
    if icc_bytes:
        extra_tags.append((ICC_PROFILE_TAG, 7, len(icc_bytes), icc_bytes, True))
    if meta.scanner_make:
        extra_tags.append((271, "s", 0, meta.scanner_make.strip(), True))
    if meta.scanner_model:
        extra_tags.append((272, "s", 0, meta.scanner_model.strip(), True))
    extra_tags.append((700, "B", len(xmp_bytes), xmp_bytes, True))

    resolution: tuple[float, float] | None = None
    resolution_unit: str | None = None
    if meta.dpi_x and meta.dpi_y and meta.dpi_x > 0 and meta.dpi_y > 0:
        resolution = (float(meta.dpi_x), float(meta.dpi_y))
        resolution_unit = "INCH"

    try:
        tifffile.imwrite(
            str(tmp),
            np.ascontiguousarray(master_u16, dtype=np.uint16),
            photometric="rgb",
            compression=_tifffile_compression(compression),
            metadata=None,
            software=software,
            datetime=scan_dt_exif,
            resolution=resolution,
            resolutionunit=resolution_unit,
            extratags=extra_tags,
        )
        append_tiff_exif_ifd(tmp, meta)
        if exiftool_bin:
            apply_exiftool_metadata(tmp, meta, exiftool_bin)
        return tmp, tmp.stat().st_size
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _write_archival_master_tiff(
    master_u16: np.ndarray,
    dest: Path,
    *,
    compression: str,
    icc_bytes: bytes | None,
    meta: FrameExportMetadata,
    exiftool_bin: str | None,
) -> int:
    tmp, size = _stage_archival_master_tiff(
        master_u16,
        dest,
        compression=compression,
        icc_bytes=icc_bytes,
        meta=meta,
        exiftool_bin=exiftool_bin,
    )
    try:
        tmp.replace(dest)
        return size
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _stage_viewing_copy(
    view_f32: np.ndarray,
    dest: Path,
    *,
    viewing_format: str,
    quality: int,
    max_edge: int | None,
    icc_bytes: bytes | None,
    meta: FrameExportMetadata,
    exiftool_bin: str | None,
) -> tuple[Path, int]:
    fmt = viewing_format.strip().lower()
    if fmt == "avif" and not features.check("avif"):
        raise RuntimeError("AVIF export requested, but Pillow AVIF support is not available")
    if fmt == "webp" and not features.check("webp"):
        raise RuntimeError("WebP export requested, but Pillow WebP support is not available")

    work = view_f32
    if max_edge is not None and max_edge > 0:
        work = _resize_max_edge(work, max_edge)

    pil_img = to_srgb_uint8(work, icc_bytes)
    exif_bytes = build_pillow_exif_bytes(meta)
    xmp_bytes = build_xmp_packet(meta)
    srgb_icc = get_srgb_icc_bytes()

    save_kwargs: dict[str, Any] = {
        "quality": int(quality),
        "icc_profile": srgb_icc,
    }
    if len(exif_bytes) <= 65000 or fmt != "jpeg":
        save_kwargs["exif"] = exif_bytes
    if fmt == "jpeg":
        pil_format = "JPEG"
        save_kwargs["optimize"] = True
        if len(xmp_bytes) <= 65000:
            save_kwargs["xmp"] = xmp_bytes
    elif fmt == "webp":
        pil_format = "WEBP"
        save_kwargs["xmp"] = xmp_bytes
    elif fmt == "avif":
        pil_format = "AVIF"
    else:
        raise ValueError(f"Unsupported viewing format: {viewing_format!r}")

    if meta.dpi_x and meta.dpi_y and meta.dpi_x > 0 and meta.dpi_y > 0:
        save_kwargs["dpi"] = (int(round(meta.dpi_x)), int(round(meta.dpi_y)))

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = _staged_temp_path(dest)
    try:
        pil_img.save(str(tmp), format=pil_format, **save_kwargs)
        if exiftool_bin:
            apply_exiftool_metadata(tmp, meta, exiftool_bin)
        return tmp, tmp.stat().st_size
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _write_viewing_copy(
    view_f32: np.ndarray,
    dest: Path,
    *,
    viewing_format: str,
    quality: int,
    max_edge: int | None,
    icc_bytes: bytes | None,
    meta: FrameExportMetadata,
    exiftool_bin: str | None,
) -> int:
    tmp, size = _stage_viewing_copy(
        view_f32,
        dest,
        viewing_format=viewing_format,
        quality=quality,
        max_edge=max_edge,
        icc_bytes=icc_bytes,
        meta=meta,
        exiftool_bin=exiftool_bin,
    )
    try:
        tmp.replace(dest)
        return size
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def export_frame_files(
    *,
    source_path: Path,
    frame_geom: FrameGeometry,
    recipe: FrameRecipe,
    is_bw: bool,
    profile: ExportProfile,
    meta: FrameExportMetadata,
    master_dest: Path | None,
    viewing_dest: Path | None,
    icc_bytes_override: bytes | None = None,
    use_exiftool: bool = True,
) -> ExportWriteResult:
    """Load untouched full-res source, render 16-bit geometry/recipe, and write outputs atomically."""
    arr, img_meta = load_full_image(source_path)
    icc_bytes = icc_bytes_override if icc_bytes_override is not None else img_meta.icc_bytes

    merged_meta = FrameExportMetadata(
        date_iso=meta.date_iso,
        scan_datetime=meta.scan_datetime or img_meta.scan_datetime,
        scanner_make=meta.scanner_make or img_meta.scanner_make,
        scanner_model=meta.scanner_model or img_meta.scanner_model,
        scanner_software=meta.scanner_software or img_meta.scanner_software,
        source_rel_path=meta.source_rel_path,
        frame_index=meta.frame_index,
        frame_count=meta.frame_count,
        is_multiframe=meta.is_multiframe,
        dpi_x=meta.dpi_x or img_meta.dpi_x,
        dpi_y=meta.dpi_y or img_meta.dpi_y,
        record_source_provenance=profile.record_source_provenance,
    )

    f32, _ = _to_float32_rgb(arr)
    geom_f32 = apply_geometry_f32(f32, frame_geom)
    toned_f32: np.ndarray | None = None

    exiftool_bin = find_exiftool() if use_exiftool else None

    master_tmp: Path | None = None
    viewing_tmp: Path | None = None
    master_bytes = 0
    viewing_bytes = 0

    try:
        if profile.export_masters and master_dest is not None:
            if profile.master_mode == "geometry_only_master":
                master_f32 = geom_f32
            else:
                toned_f32 = apply_recipe(geom_f32, recipe, is_bw=is_bw)
                master_f32 = toned_f32
            master_u16 = _from_float32_rgb(master_f32, np.dtype(np.uint16))
            master_tmp, master_bytes = _stage_archival_master_tiff(
                master_u16,
                master_dest,
                compression=profile.master_compression,
                icc_bytes=icc_bytes,
                meta=merged_meta,
                exiftool_bin=exiftool_bin,
            )

        if profile.export_viewing and viewing_dest is not None:
            if toned_f32 is None:
                toned_f32 = apply_recipe(geom_f32, recipe, is_bw=is_bw)
            viewing_tmp, viewing_bytes = _stage_viewing_copy(
                toned_f32,
                viewing_dest,
                viewing_format=profile.viewing_format,
                quality=profile.viewing_quality,
                max_edge=profile.viewing_max_edge,
                icc_bytes=icc_bytes,
                meta=merged_meta,
                exiftool_bin=exiftool_bin,
            )

        # Commit both outputs atomically only after both succeed so a viewing-copy
        # error never leaves an orphaned TIFF master on disk without its JPEG.
        final_master_dest = master_dest
        final_viewing_dest = viewing_dest
        if not profile.overwrite:
            suffix_idx = 2
            while (
                (final_master_dest is not None and final_master_dest.exists())
                or (final_viewing_dest is not None and final_viewing_dest.exists())
            ):
                if master_dest is not None:
                    final_master_dest = master_dest.with_name(
                        f"{master_dest.stem}_{suffix_idx}{master_dest.suffix}"
                    )
                if viewing_dest is not None:
                    final_viewing_dest = viewing_dest.with_name(
                        f"{viewing_dest.stem}_{suffix_idx}{viewing_dest.suffix}"
                    )
                suffix_idx += 1

        if master_tmp is not None and final_master_dest is not None:
            master_tmp.replace(final_master_dest)
        if viewing_tmp is not None and final_viewing_dest is not None:
            viewing_tmp.replace(final_viewing_dest)
    finally:
        if master_tmp is not None and master_tmp.exists():
            master_tmp.unlink(missing_ok=True)
        if viewing_tmp is not None and viewing_tmp.exists():
            viewing_tmp.unlink(missing_ok=True)

    return ExportWriteResult(
        master_path=final_master_dest if profile.export_masters else None,
        viewing_path=final_viewing_dest if profile.export_viewing else None,
        master_bytes=master_bytes,
        viewing_bytes=viewing_bytes,
    )
