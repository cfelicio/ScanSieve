"""Structured VLM orientation & quartz date OCR analyzer with roll-level disambiguation."""

from __future__ import annotations

import base64
import datetime as dt
import io
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field, field_validator, model_validator

from scansieve.ai.runtime import (
    AiRuntimeSettings,
    LlamaServerManager,
    VisionEndpointConfig,
    get_installed_runtime_info,
    load_ai_settings,
    validate_http_url,
)
from scansieve.config import AppPaths, get_app_paths
from scansieve.db.repository import CatalogRepository
from scansieve.imaging.color import load_proxy_image, to_srgb_uint8
from scansieve.imaging.geometry import FrameGeometry
from scansieve.imaging.loader import load_full_image
from scansieve.imaging.pipeline import FrameRecipe, apply_geometry_f32, apply_recipe
from scansieve.web.cache import invalidate_thumbnail

logger = logging.getLogger(__name__)

VLM_MAX_EDGE = 1536
CORNER_ZOOM_THRESHOLD = 0.85
DEFAULT_CONFIDENCE_THRESHOLD = 0.80
MAX_ROLL_DATE_SPAN_DAYS = 366

REVIEW_REASON_LOW_ROTATION = "low_rotation_confidence"
REVIEW_REASON_AMBIGUOUS_DATE = "ambiguous_date"
REVIEW_REASON_BLANK_CORRUPT = "blank_or_corrupt"
_VLM_MANAGED_REASONS = frozenset(
    {
        REVIEW_REASON_LOW_ROTATION,
        REVIEW_REASON_AMBIGUOUS_DATE,
        REVIEW_REASON_BLANK_CORRUPT,
    }
)


_DIRECTION_TO_ROTATION_CW: dict[str, int] = {
    "up": 0,
    "left": 90,
    "down": 180,
    "right": 270,
}


def _normalize_confidence(val: Any) -> Any:
    """Normalize VLM confidence values, converting 0-100 percentages to [0.0, 1.0]."""
    if val is None:
        return 0.0
    if isinstance(val, str):
        s = val.strip().rstrip("%").strip()
        if not s:
            return 0.0
        try:
            val = float(s)
        except ValueError:
            return val
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if 1.0 < f <= 100.0:
            f = f / 100.0
        return max(0.0, min(1.0, f))
    return val


class VlmFrameResponse(BaseModel):
    """Structured JSON output returned by the Vision-Language Model for one frame."""

    orientation_cue: str | None = None
    scene_top_direction: Literal["up", "left", "down", "right", "unclear"] | None = None
    rotation_deg: Literal[0, 90, 180, 270] = 0
    rotation_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    has_date_stamp: bool = False
    raw_date_text: str | None = None
    stamp_corner: (
        Literal["bottom_right", "bottom_left", "top_right", "top_left"] | None
    ) = None
    parsed_year: int | None = None
    parsed_month: int | None = None
    parsed_day: int | None = None
    date_ambiguous: bool = False
    date_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    is_blank_or_corrupt: bool = False
    notes: str | None = None

    @field_validator(
        "orientation_cue", "raw_date_text", "notes", "stamp_corner", mode="before"
    )
    @classmethod
    def _clean_optional_str(cls, val: Any) -> str | None:
        if val is None:
            return None
        text = str(val).strip()
        return text if text else None

    @field_validator("rotation_deg", mode="before")
    @classmethod
    def _clean_rotation_deg(cls, val: Any) -> Any:
        if isinstance(val, str) and val.strip().lstrip("-").isdigit():
            return int(val.strip()) % 360
        return val

    @field_validator("rotation_confidence", "date_confidence", mode="before")
    @classmethod
    def _clean_confidence(cls, val: Any) -> Any:
        return _normalize_confidence(val)

    @model_validator(mode="after")
    def _sync_rotation_from_direction(self) -> VlmFrameResponse:
        # Derive CW correction deterministically from scene_top_direction when present
        # so 90 vs 270 mental-rotation sign inversions cannot occur.
        if self.scene_top_direction in _DIRECTION_TO_ROTATION_CW:
            self.rotation_deg = _DIRECTION_TO_ROTATION_CW[self.scene_top_direction]  # type: ignore[assignment]
        return self


_CORNERS_CW: tuple[str, ...] = ("top_left", "top_right", "bottom_right", "bottom_left")
_PANEL_TO_ROTATION_CW: dict[str, int] = {"A": 0, "B": 90, "C": 180, "D": 270}


class CornerDateResponse(BaseModel):
    """Structured JSON output from the targeted high-res corner zoom date query."""

    has_date_stamp: bool = False
    raw_date_text: str | None = None
    parsed_year: int | None = None
    parsed_month: int | None = None
    parsed_day: int | None = None
    date_ambiguous: bool = False
    date_confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("raw_date_text", mode="before")
    @classmethod
    def _clean_optional_str(cls, val: Any) -> str | None:
        if val is None:
            return None
        text = str(val).strip()
        return text if text else None

    @field_validator("date_confidence", mode="before")
    @classmethod
    def _clean_confidence(cls, val: Any) -> Any:
        return _normalize_confidence(val)


class OrientationGridResponse(BaseModel):
    """Structured JSON output from the 2x2 candidate rotation verification grid."""

    reason: str | None = None
    upright_panel: Literal["A", "B", "C", "D", "unclear"] = "unclear"
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)

    @field_validator("reason", mode="before")
    @classmethod
    def _clean_reason(cls, val: Any) -> str | None:
        if val is None:
            return None
        text = str(val).strip()
        return text if text else None

    @field_validator("upright_panel", mode="before")
    @classmethod
    def _clean_panel(cls, val: Any) -> Any:
        if isinstance(val, str):
            s = val.strip()
            if s.upper() in ("A", "B", "C", "D"):
                return s.upper()
            if s.lower() == "unclear":
                return "unclear"
        return val

    @field_validator("confidence", mode="before")
    @classmethod
    def _clean_confidence(cls, val: Any) -> Any:
        return _normalize_confidence(val)


@dataclass(frozen=True, slots=True)
class VlmAnalysisSummary:
    """Aggregate summary of a VLM analysis run."""

    total_frames: int
    analyzed: int
    errors: int
    rotated_frames: int
    dated_frames: int
    corner_zoom_queries: int
    roll_resolved_frames: int
    needs_review_frames: int
    elapsed_ms: float


# ---------------------------------------------------------------------------
# Rotation Convention (matches scansieve.imaging.pipeline.apply_geometry_f32)
# ---------------------------------------------------------------------------
# ``rotation_deg`` is the CLOCKWISE angle in degrees required to make the
# raw cropped scan upright:
#   - 0   : Already upright (top of scene / heads point UP, 12 o'clock)
#   - 90  : Top of scene points LEFT (9 o'clock)  -> rotate 90 deg CW  (np.rot90 k=-1)
#   - 180 : Upside-down (top points DOWN, 6 o'clock) -> rotate 180 deg (np.rot90 k=2)
#   - 270 : Top of scene points RIGHT (3 o'clock) -> rotate 270 deg CW / 90 deg CCW (np.rot90 k=1)


def rotate_image_cw(img: np.ndarray, rotation_deg: int) -> np.ndarray:
    """Rotate image array clockwise by 0, 90, 180, or 270 degrees (matching pipeline.py)."""
    rot = int(rotation_deg) % 360
    if rot == 0:
        return img
    if rot == 90:
        return np.ascontiguousarray(np.rot90(img, k=-1))
    if rot == 180:
        return np.ascontiguousarray(np.rot90(img, k=2))
    if rot == 270:
        return np.ascontiguousarray(np.rot90(img, k=1))
    raise ValueError(
        f"Unsupported rotation_deg {rotation_deg}; expected 0, 90, 180, or 270"
    )


_FRAME_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "orientation_cue": {"type": ["string", "null"]},
        "scene_top_direction": {
            "type": "string",
            "enum": ["up", "left", "down", "right", "unclear"],
        },
        "rotation_deg": {"type": "integer", "enum": [0, 90, 180, 270]},
        "rotation_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "has_date_stamp": {"type": "boolean"},
        "raw_date_text": {"type": ["string", "null"]},
        "stamp_corner": {
            "type": ["string", "null"],
            "enum": ["bottom_right", "bottom_left", "top_right", "top_left", None],
        },
        "parsed_year": {"type": ["integer", "null"]},
        "parsed_month": {"type": ["integer", "null"]},
        "parsed_day": {"type": ["integer", "null"]},
        "date_ambiguous": {"type": "boolean"},
        "date_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "is_blank_or_corrupt": {"type": "boolean"},
        "notes": {"type": ["string", "null"]},
    },
    "required": [
        "orientation_cue",
        "scene_top_direction",
        "rotation_deg",
        "rotation_confidence",
        "has_date_stamp",
        "raw_date_text",
        "stamp_corner",
        "parsed_year",
        "parsed_month",
        "parsed_day",
        "date_ambiguous",
        "date_confidence",
        "is_blank_or_corrupt",
        "notes",
    ],
}

_CORNER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "has_date_stamp": {"type": "boolean"},
        "raw_date_text": {"type": ["string", "null"]},
        "parsed_year": {"type": ["integer", "null"]},
        "parsed_month": {"type": ["integer", "null"]},
        "parsed_day": {"type": ["integer", "null"]},
        "date_ambiguous": {"type": "boolean"},
        "date_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "required": [
        "has_date_stamp",
        "raw_date_text",
        "parsed_year",
        "parsed_month",
        "parsed_day",
        "date_ambiguous",
        "date_confidence",
    ],
}

_ORIENTATION_GRID_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "reason": {"type": ["string", "null"]},
        "upright_panel": {"type": "string", "enum": ["A", "B", "C", "D", "unclear"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "required": ["reason", "upright_panel", "confidence"],
}

_ORIENTATION_GRID_PROMPT = (
    "You are comparing 4 rotated views of the SAME digitized photo arranged in a 2x2 grid:\n"
    "- Panel A (top-left)\n"
    "- Panel B (top-right)\n"
    "- Panel C (bottom-left)\n"
    "- Panel D (bottom-right)\n"
    "Return ONLY valid JSON matching the schema.\n"
    "Look closely inside each panel to see which single panel is physically RIGHT-SIDE-UP:\n"
    "- Standing people have heads UP and feet DOWN.\n"
    "- Sky, clouds, ceilings, and tree tops are at the TOP of the panel; ground/water/floors at the BOTTOM.\n"
    "- Any signs, text, or buildings stand vertically upright rather than sideways or upside-down.\n"
    'Choose upright_panel = "A", "B", "C", or "D" (or "unclear" only if totally abstract/top-down).'
)

_SYSTEM_PROMPT = (
    "You are an archival film scan inspector. Analyze the provided digitized film photo and return ONLY valid JSON "
    "matching the requested schema.\n\n"
    "STEP 1 - ORIENTATION OBSERVATION:\n"
    "- In orientation_cue, briefly state what upright cues you see in the RAW image as shown (sky, ground/water, "
    "standing people's heads/feet, trees, buildings, readable text) and which edge of the RAW image is UP.\n"
    "- Set scene_top_direction to the edge of the RAW image that the top of the real-world scene points toward:\n"
    '  * "up"    -> Already upright (top of heads/sky is at the top edge, 12 o\'clock). rotation_deg = 0.\n'
    '  * "left"  -> Sideways with heads/sky pointing toward the LEFT edge (9 o\'clock). rotation_deg = 90.\n'
    '  * "down"  -> Upside-down with heads/sky pointing toward the BOTTOM edge (6 o\'clock). rotation_deg = 180.\n'
    '  * "right" -> Sideways with heads/sky pointing toward the RIGHT edge (3 o\'clock). rotation_deg = 270.\n'
    '  * "unclear" -> Abstract/top-down shot with no clear gravity direction (set low rotation_confidence < 0.6).\n\n'
    "STEP 2 - QUARTZ CAMERA DATE STAMP OCR:\n"
    "- Carefully inspect ALL FOUR corners of the photo for an imprinted camera date stamp "
    "(typically orange/red/yellow 7-segment LED digits, or small white/amber dot-matrix characters like "
    '"\'98 07 14", "\'01 7 8", "99 12 31", "07 14 \'98").\n'
    "- Many 1990s/2000s quartz backs print a leading apostrophe before the 2-digit year and use SPACES "
    'instead of leading zeros for single-digit months/days (e.g. "\'01  7  8" = 2001-07-08, NOT "10:78" or "10/78"). '
    "Always preserve all 3 separate numeric fields in raw_date_text.\n"
    "- Note: on sideways/upside-down scans, the date stamp will also be rotated until made upright. Always report "
    "stamp_corner relative to the UPRIGHT photo (usually bottom_right, occasionally bottom_left/top_right/top_left).\n"
    "- If you see ANY faint or small numeric date stamp (even if partially hard to read), set has_date_stamp=true, "
    "set stamp_corner, transcribe best digits in raw_date_text, and set date_confidence <= 0.75 so a zoomed crop verifies it.\n"
    "- Set date_ambiguous=true if month/day or year/month/day order cannot be determined from the digits alone.\n"
    "- Set is_blank_or_corrupt=true only if the frame is solid black/white, unexposed blank film, or severely corrupted."
)

_CORNER_SYSTEM_PROMPT = (
    "You are reading a zoomed-in corner of an upright digitized film scan to verify an imprinted quartz camera date stamp "
    "(typically orange/red/yellow 7-segment LED digits). Return ONLY valid JSON.\n"
    '- Transcribe exact digits into raw_date_text as 3 separate numbers (e.g. "\'98 07 14", "\'01 7 8", or "07 14 \'98").\n'
    '- Note that single-digit months/days are often space-padded without leading zeros (e.g. "\'01  7  8" = 2001-07-08, '
    "with the leading apostrophe marking the 2-digit year; do not misread it as a time or 2-part number).\n"
    "- Expand 2-digit years (>=70 -> 19xx, <70 -> 20xx).\n"
    "- Set date_ambiguous=true if month and day (or year) order is uncertain."
)

_DATE_FORMAT_HINTS: dict[str, str] = {
    "YY_MM_DD": (
        'User-configured quartz date order: YY MM DD (Year Month Day, e.g. "\'01 7 8" = 2001-07-08). '
        "Keep all 3 numeric fields separate in raw_date_text."
    ),
    "MM_DD_YY": (
        'User-configured quartz date order: MM DD YY (Month Day Year, e.g. "7 8 \'01" = 2001-07-08). '
        "Keep all 3 numeric fields separate in raw_date_text."
    ),
    "DD_MM_YY": (
        'User-configured quartz date order: DD MM YY (Day Month Year, e.g. "8 7 \'01" = 2001-07-08). '
        "Keep all 3 numeric fields separate in raw_date_text."
    ),
}


def _load_frame_working_srgb(
    paths: AppPaths,
    row: Any,
) -> Image.Image:
    """Render cropped, deskewed (at rotation=0), recipe-applied sRGB image for VLM inspection."""
    proxy_rel = row["proxy_rel_path"]
    proxy_abs = (paths.data_dir / str(proxy_rel)) if proxy_rel else None
    abs_path = Path(str(row["abs_path_norm"]))

    used_srgb_preview = False
    if proxy_abs is not None and proxy_abs.is_file():
        src_arr = load_proxy_image(proxy_abs)
    elif abs_path.is_file():
        src_arr, _ = load_full_image(abs_path)
    else:
        preview_rel = row["preview_rel_path"]
        preview_abs = (paths.data_dir / str(preview_rel)) if preview_rel else None
        if preview_abs is None or not preview_abs.is_file():
            raise FileNotFoundError(
                f"No accessible proxy, source, or preview for frame {row['id']}"
            )
        with Image.open(preview_abs) as im:
            src_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        used_srgb_preview = True

    if src_arr.ndim == 2:
        src_rgb = np.stack([src_arr, src_arr, src_arr], axis=-1)
    elif src_arr.ndim == 3 and src_arr.shape[2] == 1:
        ch0 = src_arr[..., 0]
        src_rgb = np.stack([ch0, ch0, ch0], axis=-1)
    else:
        src_rgb = src_arr[..., :3]

    if src_rgb.dtype == np.uint16:
        f32 = src_rgb.astype(np.float32) / 65535.0
    elif src_rgb.dtype == np.uint8:
        f32 = src_rgb.astype(np.float32) / 255.0
    else:
        f32 = np.clip(src_rgb.astype(np.float32), 0.0, 1.0)

    # Always analyze at rotation_deg=0 so predicted rotation_deg is absolute relative to raw scan
    geom = FrameGeometry(
        frame_index=int(row["frame_index"]),
        crop_x=float(row["crop_x"]),
        crop_y=float(row["crop_y"]),
        crop_w=float(row["crop_w"]),
        crop_h=float(row["crop_h"]),
        deskew_deg=float(row["deskew_deg"]),
        crop_confidence=float(row["crop_confidence"]),
        rotation_deg=0,
    )
    cropped_f32 = apply_geometry_f32(f32, geom)
    recipe = FrameRecipe.from_json_str(row["recipe_json"])
    cropped_f32 = apply_recipe(cropped_f32, recipe, is_bw=bool(row["is_bw"]))

    if used_srgb_preview:
        icc_bytes = None
    else:
        icc_raw = row["icc_bytes"]
        icc_bytes = bytes(icc_raw) if icc_raw is not None else None
    return to_srgb_uint8(cropped_f32, icc_bytes)


def _encode_pil_jpeg_b64(
    pil_img: Image.Image, *, max_edge: int | None = None, quality: int = 88
) -> str:
    img = pil_img
    if max_edge is not None and max(img.size) > max_edge:
        scale = max_edge / float(max(img.size))
        new_w = max(1, int(round(img.width * scale)))
        new_h = max(1, int(round(img.height * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def crop_corner_for_zoom(
    pil_upright_base: Image.Image,
    *,
    rotation_deg: int,
    stamp_corner: str,
    width_frac: float = 0.38,
    height_frac: float = 0.30,
) -> Image.Image:
    """Rotate frame upright by rotation_deg CW and crop the requested corner at full preview res."""
    arr = np.asarray(pil_upright_base, dtype=np.uint8)
    upright_arr = rotate_image_cw(arr, rotation_deg)
    h, w = upright_arr.shape[:2]

    cw = max(16, int(round(w * width_frac)))
    ch = max(16, int(round(h * height_frac)))

    if stamp_corner == "top_left":
        x0, y0 = 0, 0
    elif stamp_corner == "top_right":
        x0, y0 = max(0, w - cw), 0
    elif stamp_corner == "bottom_left":
        x0, y0 = 0, max(0, h - ch)
    else:  # bottom_right
        x0, y0 = max(0, w - cw), max(0, h - ch)

    patch = upright_arr[y0 : min(h, y0 + ch), x0 : min(w, x0 + cw)]
    pil_patch = Image.fromarray(patch, mode="RGB")
    if pil_patch.width < 512:
        scale = 512.0 / max(1, pil_patch.width)
        pil_patch = pil_patch.resize(
            (512, max(1, int(round(pil_patch.height * scale)))),
            Image.Resampling.BICUBIC,
        )
    return pil_patch


def remap_corner_cw(corner: str, delta_cw_deg: int) -> str:
    """Remap a corner name when rotating upright reference frame clockwise by delta_cw_deg."""
    if corner not in _CORNERS_CW:
        return corner
    steps = (int(delta_cw_deg) // 90) % 4
    idx = _CORNERS_CW.index(corner)
    return _CORNERS_CW[(idx + steps) % 4]


def build_orientation_grid_image(
    pil_base: Image.Image, *, cell_size: int = 520
) -> Image.Image:
    """Build a 2x2 comparison grid of 0, 90 CW, 180, and 270 CW views labeled A, B, C, D."""
    arr = np.asarray(pil_base, dtype=np.uint8)
    header_h = 36
    pad = 12
    grid_w = cell_size * 2 + pad * 3
    grid_h = (cell_size + header_h) * 2 + pad * 3
    canvas = Image.new("RGB", (grid_w, grid_h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=24)
    except TypeError:
        font = ImageFont.load_default()

    candidates = (("A", 0), ("B", 90), ("C", 180), ("D", 270))
    for idx, (label, rot_deg) in enumerate(candidates):
        col = idx % 2
        row = idx // 2
        cx0 = pad + col * (cell_size + pad)
        cy0 = pad + row * (cell_size + header_h + pad)

        # Header banner + border frame
        draw.rectangle(
            [cx0, cy0, cx0 + cell_size - 1, cy0 + header_h + cell_size - 1],
            outline=(110, 110, 110),
            fill=(12, 12, 12),
            width=2,
        )
        draw.rectangle(
            [cx0 + 1, cy0 + 1, cx0 + cell_size - 2, cy0 + header_h],
            fill=(40, 56, 78),
        )
        draw.text(
            (cx0 + cell_size // 2, cy0 + header_h // 2),
            label,
            fill=(255, 255, 255),
            font=font,
            anchor="mm",
        )

        rotated = Image.fromarray(rotate_image_cw(arr, rot_deg), mode="RGB")
        scale = min(
            (cell_size - 8) / max(1, rotated.width),
            (cell_size - 8) / max(1, rotated.height),
        )
        rw = max(1, int(round(rotated.width * scale)))
        rh = max(1, int(round(rotated.height * scale)))
        resized = rotated.resize((rw, rh), Image.Resampling.LANCZOS)
        px = cx0 + (cell_size - rw) // 2
        py = cy0 + header_h + (cell_size - rh) // 2
        canvas.paste(resized, (px, py))

    return canvas


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


MAX_VLM_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_VLM_ERROR_BYTES = 64 * 1024
_SECRET_KV_RE = re.compile(
    r"(?i)(authorization\s*[:=]\s*bearer\s+|bearer\s+|(?:api[_-]?key|access[_-]?token|token)\s*[:=]\s*)([^\s\"',;&]+)"
)


def _url_origin(url: str) -> tuple[str, str, int] | None:
    """Return normalized (scheme, hostname, port) origin tuple or None if invalid."""
    try:
        parsed = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in ("http", "https") or not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, host, port)


def _redact_error_text(
    text: str, secret: str | None = None, *, max_len: int = 400
) -> str:
    """Redact credentials/tokens and bound upstream error text before logging or persistence."""
    cleaned = text
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _SECRET_KV_RE.sub(lambda m: f"{m.group(1)}[REDACTED]", cleaned)
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len] + "..."
    return cleaned


class _SafeVlmRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block scheme downgrades/non-HTTP(S) redirects and strip Authorization cross-origin."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        try:
            validated_new = validate_http_url(newurl)
        except ValueError as exc:
            raise urllib.error.HTTPError(
                newurl, code, f"Blocked unsafe redirect target: {exc}", headers, fp
            ) from exc
        src_origin = _url_origin(req.full_url)
        dst_origin = _url_origin(validated_new)
        if src_origin is not None and dst_origin is not None:
            if src_origin[0] == "https" and dst_origin[0] == "http":
                raise urllib.error.HTTPError(
                    validated_new,
                    code,
                    "Blocked HTTPS-to-HTTP redirect downgrade",
                    headers,
                    fp,
                )
        redirected = super().redirect_request(
            req, fp, code, msg, headers, validated_new
        )
        if redirected is not None and src_origin != dst_origin:
            for hdr_map in (redirected.headers, redirected.unredirected_hdrs):
                for key in list(hdr_map.keys()):
                    if key.lower() == "authorization":
                        hdr_map.pop(key, None)
        return redirected


_VLM_OPENER = urllib.request.build_opener(_SafeVlmRedirectHandler())


def _post_chat_completion(
    endpoint: VisionEndpointConfig,
    *,
    system_prompt: str,
    user_text: str,
    image_b64: str,
    schema_name: str,
    json_schema: dict[str, Any],
    supervisor: LlamaServerManager | None = None,
) -> dict[str, Any]:
    """Call OpenAI-compatible /v1/chat/completions with strict JSON schema + json_object fallback."""
    url = validate_http_url(f"{endpoint.base_url.rstrip('/')}/chat/completions")
    headers = {"Content-Type": "application/json"}
    if endpoint.api_key:
        headers["Authorization"] = f"Bearer {endpoint.api_key}"

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                },
            ],
        },
    ]

    formats_to_try: list[dict[str, Any]] = [
        {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": True,
                "schema": json_schema,
            },
        },
        {"type": "json_object"},
    ]

    last_err: Exception | None = None
    for idx, resp_fmt in enumerate(formats_to_try):
        payload = {
            "model": endpoint.model_name,
            "temperature": 0.0,
            "max_tokens": 640,
            "response_format": resp_fmt,
            "messages": messages,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            guard = (
                supervisor.track_request() if supervisor is not None else nullcontext()
            )
            with guard:
                with _VLM_OPENER.open(req, timeout=endpoint.timeout_s) as resp:
                    raw_bytes = resp.read(MAX_VLM_RESPONSE_BYTES + 1)
            if len(raw_bytes) > MAX_VLM_RESPONSE_BYTES:
                raise RuntimeError(
                    f"VLM response exceeded maximum allowed size ({MAX_VLM_RESPONSE_BYTES} bytes)"
                )
            resp_data = json.loads(raw_bytes.decode("utf-8"))
            content = resp_data["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict)
                )
            parsed = json.loads(_strip_json_fences(str(content)))
            if not isinstance(parsed, dict):
                raise ValueError("VLM response JSON was not an object")
            return parsed
        except urllib.error.HTTPError as http_err:
            try:
                err_raw = http_err.read(_MAX_VLM_ERROR_BYTES).decode(
                    "utf-8", errors="replace"
                )
            finally:
                http_err.close()
            err_body = _redact_error_text(err_raw, endpoint.api_key)
            if http_err.code == 400 and idx == 0:
                last_err = RuntimeError(f"HTTP 400: {err_body}")
                continue
            raise RuntimeError(
                f"VLM endpoint HTTP {http_err.code}: {err_body}"
            ) from http_err
        except urllib.error.URLError as exc:
            safe_msg = _redact_error_text(str(exc), endpoint.api_key)
            raise RuntimeError(f"VLM endpoint unreachable: {safe_msg}") from exc
        except (json.JSONDecodeError, KeyError, IndexError, ValueError) as exc:
            last_err = exc
            if idx == 0:
                continue
            safe_msg = _redact_error_text(str(exc), endpoint.api_key)
            raise RuntimeError(f"VLM inference failed: {safe_msg}") from exc

    raise RuntimeError(f"VLM inference failed: {last_err}")


# ---------------------------------------------------------------------------
# Quartz Date Parsing & Roll-Level Format Disambiguation
# ---------------------------------------------------------------------------

_DATE_TOKEN_RE = re.compile(r"('?)(\d{1,4})")


@dataclass(frozen=True, slots=True)
class _DateToken:
    value: int
    has_apostrophe: bool
    digits: int


def expand_two_digit_year(year_val: int) -> int | None:
    """Expand 2-digit film-era year to 4-digit year (00..69 -> 20xx, 70..99 -> 19xx)."""
    if 1900 <= year_val <= 2099:
        return year_val
    if 0 <= year_val <= 99:
        if year_val >= 70:
            return 1900 + year_val
        return 2000 + year_val
    return None


def is_valid_calendar_date(
    year: int | None, month: int | None, day: int | None
) -> bool:
    """Return True if (year, month, day) represents a plausible valid calendar date."""
    if year is None or month is None or day is None:
        return False
    if year < 1950 or year > 2099:
        return False
    try:
        dt.date(year, month, day)
        return True
    except ValueError:
        return False


def _tokenize_raw_date(raw_text: str) -> list[_DateToken]:
    tokens: list[_DateToken] = []
    for apos, num_str in _DATE_TOKEN_RE.findall(raw_text):
        tokens.append(
            _DateToken(
                value=int(num_str),
                has_apostrophe=bool(apos),
                digits=len(num_str),
            )
        )
    return tokens


def infer_date_candidates(raw_text: str | None) -> dict[str, dt.date]:
    """Infer all valid calendar interpretations keyed by format ('YY_MM_DD', 'YY_DD_MM', 'MM_DD_YY', 'DD_MM_YY')."""
    if not raw_text:
        return {}
    tokens = _tokenize_raw_date(raw_text)
    if len(tokens) != 3:
        return {}

    t0, t1, t2 = tokens
    candidates: dict[str, dt.date] = {}

    t0_forced_year = t0.has_apostrophe or t0.digits == 4 or t0.value > 31
    t2_forced_year = t2.has_apostrophe or t2.digits == 4 or t2.value > 31

    # YY MM DD and YY DD MM (when t0 is plausibly the year)
    if not t2_forced_year:
        y0 = expand_two_digit_year(t0.value)
        if y0 is not None:
            if is_valid_calendar_date(y0, t1.value, t2.value):
                candidates["YY_MM_DD"] = dt.date(y0, t1.value, t2.value)
            if is_valid_calendar_date(y0, t2.value, t1.value) and t1.value != t2.value:
                # Include YY_DD_MM as an ambiguity marker when both <= 12, or as the valid candidate
                # when YY_MM_DD is impossible (e.g. '98 14 07 -> 1998-07-14).
                if (t1.value <= 12 and t2.value <= 12) or "YY_MM_DD" not in candidates:
                    candidates["YY_DD_MM"] = dt.date(y0, t2.value, t1.value)

    # MM DD YY and DD MM YY (when t2 is plausibly the year and t0 isn't forced year)
    if not t0_forced_year:
        y2 = expand_two_digit_year(t2.value)
        if y2 is not None:
            if is_valid_calendar_date(y2, t0.value, t1.value):
                candidates["MM_DD_YY"] = dt.date(y2, t0.value, t1.value)
            if is_valid_calendar_date(y2, t1.value, t0.value):
                candidates["DD_MM_YY"] = dt.date(y2, t1.value, t0.value)

    return candidates


def _resolve_single_frame_date(
    *,
    has_date_stamp: bool,
    raw_date_text: str | None,
    parsed_year: int | None,
    parsed_month: int | None,
    parsed_day: int | None,
    model_ambiguous: bool,
    preferred_format: str = "auto",
) -> tuple[str | None, bool, str | None]:
    """Validate and resolve a single frame's date without roll context.

    Returns ``(date_iso, date_ambiguous, inferred_format_tag)``.
    """
    if not has_date_stamp:
        return None, False, None

    candidates = infer_date_candidates(raw_date_text)
    if candidates:
        if preferred_format != "auto" and preferred_format in candidates:
            return candidates[preferred_format].isoformat(), False, preferred_format

        # Remove YY_DD_MM from unambiguous determination if model didn't flag it and YY_MM_DD is valid,
        # UNLESS both non-year tokens <= 12 and model flagged ambiguous.
        primary_keys = [k for k in candidates if k != "YY_DD_MM"]
        unique_dates = set(candidates.values())
        if len(candidates) == 1 or len(unique_dates) == 1:
            fmt, d = next(iter(candidates.items()))
            return d.isoformat(), False, fmt

        if not model_ambiguous and len(primary_keys) == 1 and "YY_MM_DD" in candidates:
            # e.g. '98 07 04 where model was confident it is YY_MM_DD
            return candidates["YY_MM_DD"].isoformat(), False, "YY_MM_DD"

        # Multiple valid interpretations exist (e.g. 07 04 '98, or '98 07 04 flagged ambiguous)
        # Prefer VLM's parsed date as tentative ISO if valid, else first candidate, while marking ambiguous=True
        norm_parsed_y = (
            expand_two_digit_year(parsed_year) if parsed_year is not None else None
        )
        if is_valid_calendar_date(norm_parsed_y, parsed_month, parsed_day):
            tentative = dt.date(int(norm_parsed_y), int(parsed_month), int(parsed_day))  # type: ignore[arg-type]
            for fmt, cand in candidates.items():
                if cand == tentative:
                    return tentative.isoformat(), True, None
        first_date = next(iter(candidates.values()))
        return first_date.isoformat(), True, None

    # No parseable 3-token raw_date_text -> validate VLM's parsed_year/month/day directly
    if parsed_year is not None or parsed_month is not None or parsed_day is not None:
        norm_y = expand_two_digit_year(parsed_year) if parsed_year is not None else None
        if is_valid_calendar_date(norm_y, parsed_month, parsed_day):
            iso = dt.date(int(norm_y), int(parsed_month), int(parsed_day)).isoformat()  # type: ignore[arg-type]
            return iso, bool(model_ambiguous), None
        # Invalid calendar date (e.g. Feb 30) -> null out ISO & flag ambiguous for human review
        return None, True, None

    return None, True, None


def _should_run_corner_zoom(resp: VlmFrameResponse, *, corner_zoom: bool) -> bool:
    if not corner_zoom:
        return False
    if resp.has_date_stamp:
        return True
    if resp.date_confidence < CORNER_ZOOM_THRESHOLD and (
        resp.stamp_corner is not None or resp.raw_date_text is not None
    ):
        return True
    return False


def analyze_single_frame(
    paths: AppPaths,
    row: Any,
    endpoint: VisionEndpointConfig,
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    corner_zoom: bool = True,
    verify_orientation: bool = True,
    date_format: str = "auto",
    supervisor: LlamaServerManager | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run Pass 1 (+ 2x2 upright orientation verification + optional corner zoom) VLM inference.

    Returns ``(db_update_kwargs, used_corner_zoom)``.
    """
    pil_base = _load_frame_working_srgb(paths, row)
    b64_main = _encode_pil_jpeg_b64(pil_base, max_edge=VLM_MAX_EDGE, quality=92)
    date_hint = _DATE_FORMAT_HINTS.get(date_format, "")
    pass1_user_text = (
        "Inspect this film scan frame. Determine the clockwise rotation (0, 90, 180, or 270) "
        "needed to make it upright, and check for an imprinted quartz date stamp."
    )
    if date_hint:
        pass1_user_text = f"{pass1_user_text}\n{date_hint}"

    raw_pass1 = _post_chat_completion(
        endpoint,
        system_prompt=_SYSTEM_PROMPT,
        user_text=pass1_user_text,
        image_b64=b64_main,
        schema_name="frame_vlm_analysis",
        json_schema=_FRAME_JSON_SCHEMA,
        supervisor=supervisor,
    )
    pass1 = VlmFrameResponse.model_validate(raw_pass1)

    final_rot = int(pass1.rotation_deg)
    rot_conf = float(pass1.rotation_confidence)
    rot_uncertain = pass1.scene_top_direction == "unclear"
    grid_note: str | None = None

    # Stage 2: Always run side-by-side 2x2 upright verification on non-blank frames
    # so single-image VLM upright-prior hallucinations (confident 0° on sideways photos)
    # are caught and Pass-1 vs Grid disagreements flag low_rotation_confidence.
    if verify_orientation and not pass1.is_blank_or_corrupt:
        pil_grid = build_orientation_grid_image(pil_base)
        b64_grid = _encode_pil_jpeg_b64(pil_grid, max_edge=1120, quality=90)
        raw_grid = _post_chat_completion(
            endpoint,
            system_prompt=_ORIENTATION_GRID_PROMPT,
            user_text=(
                "Compare panels A (top-left), B (top-right), C (bottom-left), and D (bottom-right) "
                "and select the single upright panel."
            ),
            image_b64=b64_grid,
            schema_name="orientation_grid_verify",
            json_schema=_ORIENTATION_GRID_SCHEMA,
            supervisor=supervisor,
        )
        grid_resp = OrientationGridResponse.model_validate(raw_grid)
        if grid_resp.upright_panel in _PANEL_TO_ROTATION_CW:
            verified_rot = _PANEL_TO_ROTATION_CW[grid_resp.upright_panel]
            grid_conf = float(grid_resp.confidence)
            if verified_rot == final_rot:
                rot_conf = max(rot_conf, grid_conf)
                rot_uncertain = False
                grid_note = f"grid={grid_resp.upright_panel}({final_rot}°)"
            else:
                # 2x2 side-by-side comparison is much stronger than single-image Pass 1;
                # only flag disagreement when the grid itself is not strongly confident (< 0.90).
                rot_uncertain = grid_conf < 0.90
                rot_conf = grid_conf
                final_rot = verified_rot
                grid_note = f"grid={grid_resp.upright_panel}({final_rot}°, disagreed)"
        else:
            rot_uncertain = True
            grid_note = "grid=unclear"

    used_zoom = False
    has_stamp = pass1.has_date_stamp
    raw_date = pass1.raw_date_text
    parsed_y = pass1.parsed_year
    parsed_m = pass1.parsed_month
    parsed_d = pass1.parsed_day
    model_ambig = pass1.date_ambiguous
    date_conf = pass1.date_confidence

    if _should_run_corner_zoom(pass1, corner_zoom=corner_zoom):
        used_zoom = True
        raw_corner = pass1.stamp_corner or "bottom_right"
        corner = remap_corner_cw(
            raw_corner, (final_rot - int(pass1.rotation_deg)) % 360
        )
        pil_corner = crop_corner_for_zoom(
            pil_base,
            rotation_deg=final_rot,
            stamp_corner=corner,
        )
        b64_corner = _encode_pil_jpeg_b64(pil_corner, max_edge=768, quality=92)
        corner_user_text = (
            f"This is a full-resolution zoom of the {corner.replace('_', ' ')} corner after rotating upright. "
            "Confirm whether a quartz date stamp is present and transcribe its exact digits."
        )
        if date_hint:
            corner_user_text = f"{corner_user_text}\n{date_hint}"
        raw_pass2 = _post_chat_completion(
            endpoint,
            system_prompt=_CORNER_SYSTEM_PROMPT,
            user_text=corner_user_text,
            image_b64=b64_corner,
            schema_name="corner_date_ocr",
            json_schema=_CORNER_JSON_SCHEMA,
            supervisor=supervisor,
        )
        pass2 = CornerDateResponse.model_validate(raw_pass2)
        has_stamp = pass2.has_date_stamp
        if pass2.has_date_stamp:
            if pass2.raw_date_text is not None:
                raw_date = pass2.raw_date_text
            parsed_y = pass2.parsed_year if pass2.parsed_year is not None else parsed_y
            parsed_m = (
                pass2.parsed_month if pass2.parsed_month is not None else parsed_m
            )
            parsed_d = pass2.parsed_day if pass2.parsed_day is not None else parsed_d
            model_ambig = pass2.date_ambiguous
            date_conf = (
                max(date_conf, pass2.date_confidence)
                if pass2.date_confidence > 0
                else pass2.date_confidence
            )
        else:
            raw_date = None
            parsed_y = parsed_m = parsed_d = None
            model_ambig = False
            date_conf = pass2.date_confidence

    date_iso, date_ambig, _ = _resolve_single_frame_date(
        has_date_stamp=has_stamp,
        raw_date_text=raw_date,
        parsed_year=parsed_y,
        parsed_month=parsed_m,
        parsed_day=parsed_d,
        model_ambiguous=model_ambig,
        preferred_format=date_format,
    )

    date_source = (
        "vlm"
        if (has_stamp and (date_iso is not None or raw_date is not None))
        else "none"
    )

    # Merge review reasons without clobbering Phase 2 geometry/state flags
    try:
        existing_reasons = json.loads(row["review_reasons_json"] or "[]")
        if not isinstance(existing_reasons, list):
            existing_reasons = []
    except (TypeError, json.JSONDecodeError):
        existing_reasons = []

    kept_reasons = [str(r) for r in existing_reasons if r not in _VLM_MANAGED_REASONS]
    vlm_reasons: list[str] = []
    if rot_conf < confidence_threshold or rot_uncertain:
        vlm_reasons.append(REVIEW_REASON_LOW_ROTATION)
    if date_ambig or (
        has_stamp and (date_iso is None or date_conf < confidence_threshold)
    ):
        vlm_reasons.append(REVIEW_REASON_AMBIGUOUS_DATE)
    if pass1.is_blank_or_corrupt:
        vlm_reasons.append(REVIEW_REASON_BLANK_CORRUPT)

    merged_reasons = list(dict.fromkeys([*kept_reasons, *vlm_reasons]))
    needs_review = bool(merged_reasons)

    notes_parts = [p for p in (pass1.notes, pass1.orientation_cue, grid_note) if p]
    combined_notes = " | ".join(notes_parts) if notes_parts else None

    update_payload = {
        "rotation_deg": int(final_rot),
        "rotation_confidence": float(rot_conf),
        "date_raw_text": raw_date,
        "date_iso": date_iso,
        "date_source": date_source,
        "date_ambiguous": bool(date_ambig),
        "date_confidence": float(date_conf),
        "needs_review": needs_review,
        "review_reasons": merged_reasons,
        "vlm_notes": combined_notes,
    }
    return update_payload, used_zoom


def disambiguate_roll_dates(
    repo: CatalogRepository,
    folder_keys: set[tuple[int, str]],
    *,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> int:
    """Disambiguate ambiguous quartz dates per folder (roll) and flag >12-month jumps."""
    if not folder_keys:
        return 0

    rows = repo.list_active_frames_in_folders(folder_keys)
    by_folder: dict[tuple[int, str], list[Any]] = {}
    for row in rows:
        rel_path = str(row["rel_path"])
        idx = rel_path.rfind("/")
        folder = rel_path[:idx] if idx >= 0 else ""
        by_folder.setdefault((int(row["root_id"]), folder), []).append(row)

    resolved_count = 0
    for _key, folder_rows in by_folder.items():
        # Step 1: Identify unambiguous formats proven by frames in this folder
        format_votes: Counter[str] = Counter()
        for row in folder_rows:
            if str(row["date_source"]) not in ("vlm", "roll_propagated"):
                continue
            raw_text = row["date_raw_text"]
            cands = infer_date_candidates(raw_text)
            if not cands:
                continue
            primary = [k for k in cands if k != "YY_DD_MM"]
            if len(cands) == 1:
                format_votes[next(iter(cands))] += 1
            elif (
                len(primary) == 1
                and "YY_MM_DD" in cands
                and not bool(row["date_ambiguous"])
            ):
                format_votes["YY_MM_DD"] += 1

        dominant_fmt: str | None = None
        if len(format_votes) == 1:
            dominant_fmt = next(iter(format_votes))
        elif len(format_votes) > 1:
            # Conflicting unambiguous formats in same folder -> cannot safely auto-resolve ambiguous siblings
            dominant_fmt = None

        # Step 2: Resolve ambiguous siblings that match the proven roll format
        effective_dates: dict[int, dt.date] = {}
        pending_updates: dict[int, dict[str, Any]] = {}

        for row in folder_rows:
            fid = int(row["id"])
            raw_text = row["date_raw_text"]
            cur_iso = row["date_iso"]
            cur_source = str(row["date_source"] or "")
            cur_ambig = bool(row["date_ambiguous"])
            cur_conf = float(row["date_confidence"])

            if (
                cur_source != "manual"
                and cur_ambig
                and raw_text
                and dominant_fmt is not None
            ):
                cands = infer_date_candidates(raw_text)
                if dominant_fmt in cands:
                    resolved_dt = cands[dominant_fmt]
                    effective_dates[fid] = resolved_dt
                    try:
                        reasons = [
                            str(r)
                            for r in json.loads(row["review_reasons_json"] or "[]")
                        ]
                    except (TypeError, json.JSONDecodeError):
                        reasons = []
                    # Only clear ambiguous_date when OCR confidence meets the configured threshold
                    new_reasons = [
                        r for r in reasons if r != REVIEW_REASON_AMBIGUOUS_DATE
                    ]
                    if (
                        cur_conf < confidence_threshold
                        and REVIEW_REASON_AMBIGUOUS_DATE not in new_reasons
                    ):
                        new_reasons.append(REVIEW_REASON_AMBIGUOUS_DATE)
                    note_suffix = f"Resolved {dominant_fmt} from roll"
                    existing_note = row["vlm_notes"]
                    new_note = (
                        f"{existing_note}; {note_suffix}"
                        if existing_note
                        else note_suffix
                    )
                    pending_updates[fid] = {
                        "date_iso": resolved_dt.isoformat(),
                        "date_source": "roll_propagated",
                        "date_ambiguous": False,
                        "needs_review": bool(new_reasons),
                        "review_reasons": new_reasons,
                        "vlm_notes": new_note,
                    }
                    resolved_count += 1
                    continue

            if cur_iso:
                try:
                    effective_dates[fid] = dt.date.fromisoformat(str(cur_iso))
                except ValueError:
                    pass

        # Step 3: Check for >12-month date jumps across the roll
        if len(effective_dates) >= 2:
            ordinals = sorted(d.toordinal() for d in effective_dates.values())
            if len(ordinals) == 2:
                jump_ids = (
                    set(effective_dates.keys())
                    if (ordinals[1] - ordinals[0]) > MAX_ROLL_DATE_SPAN_DAYS
                    else set()
                )
            else:
                mid = len(ordinals) // 2
                median_ord = (
                    ordinals[mid]
                    if len(ordinals) % 2 == 1
                    else (ordinals[mid - 1] + ordinals[mid]) // 2
                )
                jump_ids = {
                    fid
                    for fid, eff_dt in effective_dates.items()
                    if abs(eff_dt.toordinal() - median_ord) > MAX_ROLL_DATE_SPAN_DAYS
                }

            for row in folder_rows:
                fid = int(row["id"])
                if str(row["date_source"] or "") == "manual":
                    continue
                eff_dt = effective_dates.get(fid)
                if eff_dt is None or fid not in jump_ids:
                    continue
                if fid in pending_updates:
                    upd = pending_updates[fid]
                    reasons = list(upd["review_reasons"])
                    if REVIEW_REASON_AMBIGUOUS_DATE not in reasons:
                        reasons.append(REVIEW_REASON_AMBIGUOUS_DATE)
                    upd["date_ambiguous"] = True
                    upd["needs_review"] = True
                    upd["review_reasons"] = reasons
                    resolved_count = max(0, resolved_count - 1)
                else:
                    try:
                        reasons = [
                            str(r)
                            for r in json.loads(row["review_reasons_json"] or "[]")
                        ]
                    except (TypeError, json.JSONDecodeError):
                        reasons = []
                    if REVIEW_REASON_AMBIGUOUS_DATE not in reasons:
                        reasons.append(REVIEW_REASON_AMBIGUOUS_DATE)
                    pending_updates[fid] = {
                        "date_iso": eff_dt.isoformat(),
                        "date_source": str(row["date_source"]),
                        "date_ambiguous": True,
                        "needs_review": True,
                        "review_reasons": reasons,
                        "vlm_notes": row["vlm_notes"],
                    }

        revs_by_id = {int(r["id"]): int(r["revision"]) for r in folder_rows}
        for fid, upd in pending_updates.items():
            updated = repo.update_frame_roll_date(
                fid,
                date_iso=upd["date_iso"],
                date_source=upd["date_source"],
                date_ambiguous=upd["date_ambiguous"],
                needs_review=upd["needs_review"],
                review_reasons=upd["review_reasons"],
                vlm_notes=upd.get("vlm_notes"),
                expected_revision=revs_by_id.get(fid),
            )
            if not updated and not upd["date_ambiguous"]:
                resolved_count = max(0, resolved_count - 1)

    return resolved_count


def _resolve_endpoint_for_run(
    paths: AppPaths,
    settings: AiRuntimeSettings,
    *,
    endpoint_url: str | None = None,
    model_name: str | None = None,
    supervisor: LlamaServerManager | None = None,
) -> tuple[VisionEndpointConfig, LlamaServerManager | None]:
    """Resolve either an external endpoint or start/use managed LlamaServerManager."""
    if endpoint_url:
        override_url = validate_http_url(endpoint_url.strip())
        configured_origin = (
            _url_origin(settings.external_base_url)
            if settings.external_base_url.strip()
            else None
        )
        same_origin = (
            configured_origin is not None
            and _url_origin(override_url) == configured_origin
        )
        return (
            VisionEndpointConfig(
                base_url=override_url,
                model_name=(model_name or settings.external_model or "vlm").strip(),
                api_key=(settings.external_api_key or None) if same_origin else None,
                is_managed=False,
            ),
            None,
        )

    if settings.mode == "external":
        if not settings.external_base_url.strip():
            raise ValueError(
                "External AI endpoint mode is enabled, but external_base_url is empty."
            )
        return (
            VisionEndpointConfig(
                base_url=settings.external_base_url.strip(),
                model_name=(model_name or settings.external_model or "vlm").strip(),
                api_key=settings.external_api_key or None,
                is_managed=False,
            ),
            None,
        )

    info = get_installed_runtime_info(paths, profile_id=settings.model_profile)
    if not info.installed:
        raise RuntimeError(
            "Local VLM runtime/model is not installed in data/runtime/. "
            "Run 'scansieve ai download' (or use Settings -> AI Runtime in the web UI), "
            "or provide --endpoint URL."
        )

    mgr = supervisor or LlamaServerManager(
        paths,
        backend=settings.backend,
        model_profile=settings.model_profile,
        gpu_layers=settings.gpu_layers,
        ctx_size=settings.ctx_size,
        parallel_slots=settings.parallel_slots,
        idle_timeout_s=float(settings.idle_timeout_s),
    )
    ep = mgr.build_endpoint_config()
    return ep, mgr


def _format_duration_short(seconds: float) -> str:
    total_s = max(0, int(round(seconds)))
    mins, secs = divmod(total_s, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


_MAX_AI_LOG_BYTES = 5 * 1024 * 1024  # 5 MiB rotation cap


def _append_ai_log(logs_dir: Path, line: str) -> None:
    try:
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / "ai_analysis.log"
        if log_path.is_file() and log_path.stat().st_size >= _MAX_AI_LOG_BYTES:
            backup = logs_dir / "ai_analysis.log.1"
            log_path.replace(backup)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(line)
    except OSError:
        pass


def analyze_catalog_vlm(
    *,
    paths: AppPaths | None = None,
    reanalyze: bool = False,
    endpoint_url: str | None = None,
    model_name: str | None = None,
    confidence_threshold: float | None = None,
    corner_zoom: bool | None = None,
    verify_orientation: bool = True,
    date_format: str | None = None,
    job_id: int | None = None,
    supervisor: LlamaServerManager | None = None,
    stop_supervisor_on_finish: bool = True,
    cancel_event: threading.Event | None = None,
) -> VlmAnalysisSummary:
    """Run VLM orientation + quartz date analysis and roll disambiguation over catalog frames."""
    t0 = time.perf_counter()
    app_paths = paths or get_app_paths()
    repo = CatalogRepository(app_paths.db_path)
    settings = load_ai_settings(repo)

    if settings.mode == "disabled" and not endpoint_url:
        raise RuntimeError("AI analysis is disabled in settings (--no-ai mode).")

    eff_threshold = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else settings.confidence_threshold
    )
    eff_corner_zoom = settings.corner_zoom if corner_zoom is None else bool(corner_zoom)
    eff_date_format = str(
        date_format if date_format is not None else settings.date_format
    )

    rows = repo.list_frames_for_vlm(reanalyze=reanalyze)
    total = len(rows)

    if job_id is None:
        job_id = repo.create_job(
            "analyze_vlm",
            total_items=total,
            message=f"Queued VLM analysis for {total} frame(s)",
        )
    else:
        repo.update_job(
            job_id,
            status="running",
            total_items=total,
            completed_items=0,
            failed_items=0,
            message=f"Starting VLM analysis for {total} frame(s)",
        )

    if total == 0:
        repo.finish_job(
            job_id,
            status="completed",
            completed_items=0,
            failed_items=0,
            message="No unanalyzed frames found",
        )
        return VlmAnalysisSummary(
            total_frames=0,
            analyzed=0,
            errors=0,
            rotated_frames=0,
            dated_frames=0,
            corner_zoom_queries=0,
            roll_resolved_frames=0,
            needs_review_frames=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    managed_mgr: LlamaServerManager | None = None
    analyzed = 0
    errors = 0
    rotated_frames = 0
    dated_frames = 0
    zoom_count = 0
    needs_review_frames = 0
    touched_folders: set[tuple[int, str]] = set()
    analyzed_frame_ids: list[int] = []
    was_cancelled = False

    def _is_cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    try:
        if _is_cancelled():
            was_cancelled = True
        else:
            connect_msg = (
                "Connecting to external VLM endpoint..."
                if (endpoint_url or settings.mode == "external")
                else "Loading local VLM runtime & model into memory/VRAM..."
            )
            repo.update_job(job_id, message=connect_msg)
            endpoint, managed_mgr = _resolve_endpoint_for_run(
                app_paths,
                settings,
                endpoint_url=endpoint_url,
                model_name=model_name,
                supervisor=supervisor,
            )

            infer_t0 = time.monotonic()
            error_samples: list[str] = []
            for idx, row in enumerate(rows, start=1):
                if _is_cancelled():
                    was_cancelled = True
                    break
                fid = int(row["id"])
                rel_path = str(row["rel_path"])
                folder_idx = rel_path.rfind("/")
                folder = rel_path[:folder_idx] if folder_idx >= 0 else ""

                done_so_far = idx - 1
                if done_so_far > 0:
                    avg_s = (time.monotonic() - infer_t0) / done_so_far
                    eta_str = _format_duration_short(avg_s * (total - done_so_far))
                    pre_msg = f"AI {idx}/{total} ({avg_s:.1f}s/frame, ETA ~{eta_str}): {rel_path}"
                else:
                    pre_msg = f"AI {idx}/{total}: {rel_path}"
                repo.update_job(
                    job_id,
                    completed_items=done_so_far,
                    failed_items=errors,
                    message=pre_msg,
                )

                try:
                    upd, used_zoom = analyze_single_frame(
                        app_paths,
                        row,
                        endpoint,
                        confidence_threshold=eff_threshold,
                        corner_zoom=eff_corner_zoom,
                        verify_orientation=verify_orientation,
                        date_format=eff_date_format,
                        supervisor=managed_mgr,
                    )
                    if managed_mgr is not None:
                        managed_mgr.touch()

                    applied = repo.apply_vlm_frame_result(
                        fid,
                        expected_revision=int(row["revision"]),
                        **upd,
                    )
                    if not applied:
                        logger.info(
                            "Skipped stale VLM write for %s (frame modified mid-job)",
                            rel_path,
                        )
                        continue
                    invalidate_thumbnail(app_paths, fid)
                    _append_ai_log(
                        app_paths.logs_dir,
                        f"{rel_path} | rot={upd['rotation_deg']} ({upd['rotation_confidence']:.2f}) | "
                        f"date={upd['date_iso'] or upd['date_raw_text'] or '-'} | notes={upd['vlm_notes'] or '-'}\n",
                    )
                    analyzed += 1
                    analyzed_frame_ids.append(fid)
                    if used_zoom:
                        zoom_count += 1
                    if upd["rotation_deg"] != 0:
                        rotated_frames += 1
                    if upd["date_iso"] is not None:
                        dated_frames += 1
                    if upd["needs_review"]:
                        needs_review_frames += 1
                    touched_folders.add((int(row["root_id"]), folder))
                except Exception as exc:
                    if _is_cancelled():
                        was_cancelled = True
                        break
                    errors += 1
                    err_entry = f"{rel_path}: {type(exc).__name__}: {exc}"
                    logger.warning("VLM analysis failed for %s", err_entry)
                    if len(error_samples) < 5:
                        error_samples.append(err_entry)
                    _append_ai_log(
                        app_paths.logs_dir,
                        f"{rel_path} | ERROR: {type(exc).__name__}: {exc}\n",
                    )

                if _is_cancelled():
                    was_cancelled = True
                    break

                avg_s = (time.monotonic() - infer_t0) / idx
                eta_s = avg_s * (total - idx)
                eta_suffix = (
                    f", ETA ~{_format_duration_short(eta_s)}" if idx < total else ""
                )
                repo.update_job(
                    job_id,
                    completed_items=idx,
                    failed_items=errors,
                    message=f"Analyzed {idx}/{total} ({avg_s:.1f}s/frame{eta_suffix}) - {rel_path}",
                )

        roll_resolved = disambiguate_roll_dates(
            repo,
            touched_folders,
            confidence_threshold=eff_threshold,
        )
        if analyzed_frame_ids:
            re_dated = 0
            re_review = 0
            with repo.connection() as conn:
                placeholders = ",".join("?" for _ in analyzed_frame_ids)
                for cnt_row in conn.execute(
                    f"SELECT date_iso, needs_review FROM frames WHERE id IN ({placeholders})",
                    analyzed_frame_ids,
                ).fetchall():
                    if cnt_row["date_iso"] is not None:
                        re_dated += 1
                    if bool(cnt_row["needs_review"]):
                        re_review += 1
            dated_frames = re_dated
            needs_review_frames = re_review

        if was_cancelled:
            repo.finish_job(
                job_id,
                status="cancelled",
                completed_items=analyzed,
                failed_items=errors,
                message=(
                    f"Cancelled after {analyzed}/{total} frames "
                    f"({rotated_frames} rotated, {dated_frames} dated)"
                ),
            )
        else:
            # Re-count needs_review & dated across touched frames after roll disambiguation
            job_status = (
                "failed"
                if (total > 0 and analyzed == 0 and errors > 0)
                else "completed"
            )
            err_suffix = f", {errors} error(s)" if errors > 0 else ""
            if error_samples:
                err_suffix += f": {error_samples[0]}"
            repo.finish_job(
                job_id,
                status=job_status,
                completed_items=analyzed,
                failed_items=errors,
                message=(
                    f"VLM analyzed {analyzed}/{total} frames "
                    f"({rotated_frames} rotated, {dated_frames} dated, {roll_resolved} roll-resolved{err_suffix})"
                ),
            )
        return VlmAnalysisSummary(
            total_frames=total,
            analyzed=analyzed,
            errors=errors,
            rotated_frames=rotated_frames,
            dated_frames=dated_frames,
            corner_zoom_queries=zoom_count,
            roll_resolved_frames=roll_resolved,
            needs_review_frames=needs_review_frames,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except Exception as exc:
        if _is_cancelled():
            repo.finish_job(
                job_id,
                status="cancelled",
                completed_items=analyzed,
                failed_items=errors,
                message=f"Cancelled after {analyzed}/{total} frames",
            )
            return VlmAnalysisSummary(
                total_frames=total,
                analyzed=analyzed,
                errors=errors,
                rotated_frames=rotated_frames,
                dated_frames=dated_frames,
                corner_zoom_queries=zoom_count,
                roll_resolved_frames=0,
                needs_review_frames=needs_review_frames,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        repo.finish_job(
            job_id,
            status="failed",
            completed_items=analyzed,
            failed_items=max(1, errors),
            message=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        if managed_mgr is not None and stop_supervisor_on_finish:
            managed_mgr.stop()
