"""Format-agnostic 16-bit NEF/TIFF loader with SubIFD selection and root-IFD inheritance."""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import ImageCms

from scansieve.config import SUPPORTED_EXTENSIONS

ICC_PROFILE_TAG = 34675

_DOT_OR_COLON_DATETIME_RE = re.compile(
    r"^\s*(\d{4})[.:/-](\d{2})[.:/-](\d{2})(?:[T\s]+(\d{2})[.:](\d{2})[.:](\d{2}))?\s*$"
)


@dataclass(frozen=True, slots=True)
class ImageMeta:
    """Normalized metadata for a selected full-resolution image plane."""

    path: Path
    selected_ifd_label: str
    page_index: int
    subifd_path: tuple[int, ...]
    width: int
    height: int
    bit_depth: int
    channels: int
    has_ir_channel: bool
    icc_name: str | None
    icc_bytes: bytes | None
    scanner_make: str | None
    scanner_model: str | None
    scanner_software: str | None
    scan_datetime: str | None
    dpi_x: float | None
    dpi_y: float | None
    resolution_unit: int | None
    inspect_ms: float = 0.0
    load_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class _CandidatePlane:
    root_index: int
    subifd_path: tuple[int, ...]
    page: tifffile.TiffPage
    width: int
    height: int
    area: int
    bit_depth: int
    channels: int


def normalize_scanner_datetime(raw: Any) -> str | None:
    """Normalize scanner timestamp formats (including Nikon dot format) to ISO-8601."""
    if raw is None:
        return None
    text = _clean_tag_str(raw)
    if not text:
        return None
    match = _DOT_OR_COLON_DATETIME_RE.match(text)
    if match:
        year, month, day, hour, minute, second = match.groups()
        if hour is not None and minute is not None and second is not None:
            return f"{year}-{month}-{day}T{hour}:{minute}:{second}"
        return f"{year}-{month}-{day}"
    return text


def parse_icc_profile_name(icc_bytes: bytes | None) -> str | None:
    """Extract a human-readable profile name from raw ICC bytes via LittleCMS2."""
    if not icc_bytes:
        return None
    try:
        profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        desc = ImageCms.getProfileDescription(profile)
        if desc and desc.strip():
            return desc.strip()
        name = ImageCms.getProfileName(profile)
        if name and name.strip():
            return name.strip()
    except (ImageCms.PyCMSError, OSError, ValueError):
        return None
    return None


def _clean_tag_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"[\x00-\x1f\x7f]", "", text).strip()
    return text or None


def _get_tag_value(page: tifffile.TiffPage, name_or_code: str | int) -> Any:
    tag = page.tags.get(name_or_code)
    return tag.value if tag is not None else None


def _parse_rational(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        if den:
            val = float(num) / float(den)
            return val if val > 0 else None
    return None


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_dpi(raw_res: float | None, res_unit: int | None) -> float | None:
    if raw_res is None or res_unit == 1:
        return None
    if res_unit == 3:
        # TIFF ResolutionUnit 3 = centimeters -> convert px/cm to DPI
        return round(raw_res * 2.54, 4)
    return round(raw_res, 4)


def _iter_planes(
    page: tifffile.TiffPage,
    root_index: int,
    subifd_path: tuple[int, ...],
    seen: set[int] | None = None,
) -> list[_CandidatePlane]:
    visited = seen if seen is not None else set()
    page_key = int(getattr(page, "offset", 0) or 0) or id(page)
    if page_key in visited:
        return []
    visited.add(page_key)

    planes: list[_CandidatePlane] = []
    width = int(getattr(page, "imagewidth", 0) or 0)
    height = int(getattr(page, "imagelength", 0) or 0)
    samples = int(getattr(page, "samplesperpixel", 0) or 0)
    if samples == 0 and getattr(page, "ndim", 0) >= 2:
        samples = 1 if page.ndim == 2 else int(page.shape[-1])
    bits = int(getattr(page, "bitspersample", 0) or 0)
    if bits == 0 and getattr(page, "dtype", None) is not None:
        bits = int(page.dtype.itemsize * 8)

    if width > 0 and height > 0:
        planes.append(
            _CandidatePlane(
                root_index=root_index,
                subifd_path=subifd_path,
                page=page,
                width=width,
                height=height,
                area=width * height,
                bit_depth=bits,
                channels=max(samples, 1),
            )
        )

    subpages = getattr(page, "pages", None)
    if subpages:
        for idx, subpage in enumerate(subpages):
            if isinstance(subpage, tifffile.TiffPage):
                planes.extend(
                    _iter_planes(subpage, root_index, (*subifd_path, idx), visited)
                )
    return planes


def _select_best_plane(
    tif: tifffile.TiffFile,
) -> tuple[_CandidatePlane, list[_CandidatePlane]]:
    all_planes: list[_CandidatePlane] = []
    for root_idx, root_page in enumerate(tif.pages):
        if isinstance(root_page, tifffile.TiffPage):
            all_planes.extend(_iter_planes(root_page, root_idx, ()))
    if not all_planes:
        raise ValueError("TIFF/NEF file contains no readable image planes.")

    # Prefer largest pixel area; break ties toward color (>=3 channels), higher bit depth, more channels.
    best = max(
        all_planes,
        key=lambda p: (p.area, 1 if p.channels >= 3 else 0, p.bit_depth, p.channels),
    )
    return best, all_planes


def _detect_ir_channel(
    best: _CandidatePlane, all_planes: list[_CandidatePlane]
) -> bool:
    photometric = _safe_int(_get_tag_value(best.page, "PhotometricInterpretation"))
    if best.channels == 4 and photometric != 5:  # 5 = CMYK (SEPARATED), not RGBI
        return True
    for plane in all_planes:
        if plane is best:
            continue
        if (
            plane.width == best.width
            and plane.height == best.height
            and plane.channels == 1
        ):
            page_name = _clean_tag_str(_get_tag_value(plane.page, "PageName")) or ""
            if "ir" in page_name.lower() or "infrared" in page_name.lower():
                return True
            # Separate full-resolution grayscale plane alongside an RGB plane
            if best.channels == 3:
                return True
    return False


def _format_ifd_label(root_index: int, subifd_path: tuple[int, ...]) -> str:
    if not subifd_path:
        return f"Page {root_index}"
    sub = " -> ".join(f"SubIFD {i}" for i in subifd_path)
    return f"Page {root_index} -> {sub}"


def _extract_meta(
    path: Path, tif: tifffile.TiffFile, inspect_ms: float, load_ms: float = 0.0
) -> tuple[_CandidatePlane, ImageMeta]:
    best, all_planes = _select_best_plane(tif)
    branch_root = (
        tif.pages[best.root_index]
        if 0 <= best.root_index < len(tif.pages)
        else best.page
    )
    if not isinstance(branch_root, tifffile.TiffPage):
        branch_root = best.page
    file_root = (
        tif.pages[0]
        if len(tif.pages) > 0 and isinstance(tif.pages[0], tifffile.TiffPage)
        else branch_root
    )
    sel_page = best.page

    def _inherit(tag_key: str | int) -> Any:
        val = _get_tag_value(sel_page, tag_key)
        if val is None and sel_page is not branch_root:
            val = _get_tag_value(branch_root, tag_key)
        if val is None and file_root is not sel_page and file_root is not branch_root:
            val = _get_tag_value(file_root, tag_key)
        return val

    raw_icc = _inherit(ICC_PROFILE_TAG)
    icc_bytes: bytes | None = bytes(raw_icc) if raw_icc else None
    icc_name = parse_icc_profile_name(icc_bytes)

    make = _clean_tag_str(_inherit("Make"))
    model = _clean_tag_str(_inherit("Model"))
    software = _clean_tag_str(_inherit("Software"))
    raw_dt = _inherit("DateTimeOriginal") or _inherit("DateTime")
    scan_datetime = normalize_scanner_datetime(raw_dt)

    raw_res_unit = _inherit("ResolutionUnit")
    res_unit = _safe_int(raw_res_unit)
    raw_xres = _inherit("XResolution")
    raw_yres = _inherit("YResolution")

    # Some writers/SubIFDs emit placeholder ResolutionUnit=1 (NONE) with 1/1; prefer root IFD's real DPI.
    if res_unit in (None, 1):
        for fallback_page in (branch_root, file_root):
            if fallback_page is sel_page:
                continue
            cand_unit = _safe_int(_get_tag_value(fallback_page, "ResolutionUnit"))
            if cand_unit in (2, 3):
                res_unit = cand_unit
                raw_xres = _get_tag_value(fallback_page, "XResolution") or raw_xres
                raw_yres = _get_tag_value(fallback_page, "YResolution") or raw_yres
                break

    dpi_x = _to_dpi(_parse_rational(raw_xres), res_unit)
    dpi_y = _to_dpi(_parse_rational(raw_yres), res_unit)

    has_ir = _detect_ir_channel(best, all_planes)
    meta = ImageMeta(
        path=path,
        selected_ifd_label=_format_ifd_label(best.root_index, best.subifd_path),
        page_index=best.root_index,
        subifd_path=best.subifd_path,
        width=best.width,
        height=best.height,
        bit_depth=best.bit_depth,
        channels=best.channels,
        has_ir_channel=has_ir,
        icc_name=icc_name,
        icc_bytes=icc_bytes,
        scanner_make=make,
        scanner_model=model,
        scanner_software=software,
        scan_datetime=scan_datetime,
        dpi_x=dpi_x,
        dpi_y=dpi_y,
        resolution_unit=res_unit,
        inspect_ms=round(inspect_ms, 2),
        load_ms=round(load_ms, 2),
    )
    return best, meta


def _validate_supported_path(path: Path | str) -> Path:
    resolved = Path(path)
    if resolved.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported scan extension: {resolved.suffix!r} (expected .nef, .tif, .tiff)"
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"Scan file not found: {resolved}")
    return resolved


def inspect_file(path: Path | str) -> ImageMeta:
    """Inspect headers, SubIFDs, ICC profile, and scanner metadata without decoding pixels."""
    file_path = _validate_supported_path(path)
    t0 = time.perf_counter()
    with tifffile.TiffFile(file_path) as tif:
        inspect_ms = (time.perf_counter() - t0) * 1000.0
        _, meta = _extract_meta(file_path, tif, inspect_ms=inspect_ms)
        return meta


def _normalize_pixel_array(
    arr: np.ndarray, page: tifffile.TiffPage, meta: ImageMeta
) -> np.ndarray:
    """Normalize layout to (H, W, 3) or (H, W) and preserve native 16-bit/8-bit depth."""
    photometric = _safe_int(_get_tag_value(page, "PhotometricInterpretation"))
    if photometric == 5:
        raise ValueError(
            "Unsupported TIFF photometric interpretation: CMYK (SEPARATED)"
        )

    if np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            f"Unsupported floating-point TIFF dtype: {arr.dtype} (expected uint8 or uint16)"
        )
    if np.issubdtype(arr.dtype, np.signedinteger):
        raise ValueError(
            f"Unsupported signed integer TIFF dtype: {arr.dtype} (expected uint8 or uint16)"
        )
    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255
    elif not (arr.dtype.kind == "u" and arr.dtype.itemsize in (1, 2)):
        raise ValueError(
            f"Unsupported TIFF pixel dtype: {arr.dtype} (expected uint8 or uint16)"
        )

    # Convert planar (C, H, W) to chunky (H, W, C) when PlanarConfiguration == 2.
    planar = _safe_int(_get_tag_value(page, "PlanarConfiguration"))
    if arr.ndim == 3 and (
        planar == 2
        or (
            planar is None
            and arr.shape[0] in (1, 3, 4)
            and arr.shape[0] == meta.channels
            and arr.shape[2] != meta.channels
        )
    ):
        arr = np.moveaxis(arr, 0, -1)

    if arr.ndim == 3 and arr.shape[2] == 2:
        raise ValueError(
            "Unsupported 2-channel TIFF (gray+alpha / gray+IR is not yet supported)"
        )

    # Slice RGB cleanly when extra channels (e.g., 4th IR channel) are present.
    if arr.ndim == 3:
        if arr.shape[2] >= 3:
            arr = arr[..., :3]
        elif arr.shape[2] == 1:
            arr = arr[..., 0]

    # Ensure native byte-order without silently downcasting 16-bit data to uint8.
    if meta.bit_depth > 8:
        if arr.dtype != np.uint16:
            arr = np.asarray(arr, dtype=np.uint16)
    else:
        if arr.dtype != np.uint8:
            arr = np.asarray(arr, dtype=np.uint8)

    return np.ascontiguousarray(arr)


def load_full_image(path: Path | str) -> tuple[np.ndarray, ImageMeta]:
    """Load the largest-resolution image plane with full bit depth and inherited metadata."""
    file_path = _validate_supported_path(path)
    t0 = time.perf_counter()
    with tifffile.TiffFile(file_path) as tif:
        t_header = time.perf_counter()
        best, meta = _extract_meta(file_path, tif, inspect_ms=(t_header - t0) * 1000.0)
        arr = best.page.asarray()
        arr = _normalize_pixel_array(arr, best.page, meta)
        total_ms = (time.perf_counter() - t0) * 1000.0

    final_meta = ImageMeta(
        path=meta.path,
        selected_ifd_label=meta.selected_ifd_label,
        page_index=meta.page_index,
        subifd_path=meta.subifd_path,
        width=meta.width,
        height=meta.height,
        bit_depth=meta.bit_depth,
        channels=meta.channels,
        has_ir_channel=meta.has_ir_channel,
        icc_name=meta.icc_name,
        icc_bytes=meta.icc_bytes,
        scanner_make=meta.scanner_make,
        scanner_model=meta.scanner_model,
        scanner_software=meta.scanner_software,
        scan_datetime=meta.scan_datetime,
        dpi_x=meta.dpi_x,
        dpi_y=meta.dpi_y,
        resolution_unit=meta.resolution_unit,
        inspect_ms=meta.inspect_ms,
        load_ms=round(total_ms, 2),
    )
    return arr, final_meta
