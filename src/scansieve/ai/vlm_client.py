"""OpenAI-compatible vision HTTP client, VLM response schemas, prompts, and visual prep helpers."""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from contextlib import nullcontext
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field, field_validator, model_validator

from scansieve.ai.runtime import (
    LlamaServerManager,
    VisionEndpointConfig,
    validate_http_url,
)
from scansieve.imaging.color import rotate_image_cw

_DIRECTION_TO_ROTATION_CW: dict[str, int] = {
    "up": 0,
    "left": 90,
    "down": 180,
    "right": 270,
}

_CORNERS_CW: tuple[str, ...] = ("top_left", "top_right", "bottom_right", "bottom_left")
_PANEL_TO_ROTATION_CW: dict[str, int] = {"A": 0, "B": 90, "C": 180, "D": 270}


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
        if self.scene_top_direction in _DIRECTION_TO_ROTATION_CW:
            self.rotation_deg = _DIRECTION_TO_ROTATION_CW[self.scene_top_direction]  # type: ignore[assignment]
        return self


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
    else:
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
            if not err_body and http_err.reason:
                err_body = _redact_error_text(str(http_err.reason), endpoint.api_key)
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
