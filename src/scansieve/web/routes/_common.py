"""Shared response models, constants, and input parsers for ScanSieve API routes."""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

_VALID_STATUSES = frozenset({"pending", "approved", "rejected"})
_VALID_CROP_ASPECT_MODES = frozenset(
    {"keep", "free", "source", "3:2", "2:3", "4:3", "3:4", "6:7", "1:1", "16:9"}
)
_VALID_ROTATIONS = frozenset({0, 90, 180, 270})
_VALID_DATE_SOURCES = frozenset({"vlm", "roll_propagated", "manual", "none"})
_MAX_EXPORT_WORKERS = 32


def _require_bool(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    raise ValueError(f"{name} must be a boolean")


def _require_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer")
    return val


def _require_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a number")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be a finite number")
    return f


def _require_int_list(val: Any, name: str) -> list[int]:
    if not isinstance(val, list):
        raise ValueError(f"{name} must be a list of integers")
    return [_require_int(item, f"{name}[]") for item in val]


def _validate_workers(val: Any) -> int:
    workers = _require_int(val, "workers")
    if workers < 1 or workers > _MAX_EXPORT_WORKERS:
        raise ValueError(f"workers must be between 1 and {_MAX_EXPORT_WORKERS}")
    return workers


@dataclass(frozen=True, slots=True)
class ApiResponse:
    """Serialized HTTP response returned by API route handlers."""

    status: int
    content_type: str
    body: bytes
    cache_control: str = "no-store"


def json_response(data: Any, status: int = HTTPStatus.OK) -> ApiResponse:
    return ApiResponse(
        status=int(status),
        content_type="application/json; charset=utf-8",
        body=json.dumps(data).encode("utf-8"),
        cache_control="no-store",
    )


def error_response(message: str, status: int = HTTPStatus.BAD_REQUEST) -> ApiResponse:
    return json_response({"error": message}, status=status)


def _parse_bool_param(raw: str | None) -> bool | None:
    if raw is None or raw == "":
        return None
    val = raw.strip().lower()
    if val in ("1", "true", "yes"):
        return True
    if val in ("0", "false", "no"):
        return False
    raise ValueError(f"Invalid boolean parameter: {raw!r}")


def _parse_int_param(raw: str | None, *, default: int | None = None) -> int | None:
    if raw is None or raw == "":
        return default
    return int(raw)


def _first(qs: dict[str, list[str]], key: str) -> str | None:
    vals = qs.get(key)
    return vals[0] if vals else None


def _validate_unit_float(val: Any, name: str) -> float:
    f = _require_float(val, name)
    if f < 0.0 or f > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0]")
    return round(f, 6)


def _validate_iso_date(raw: str) -> str:
    try:
        parsed = dt.date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date (expected YYYY-MM-DD): {raw!r}") from exc
    return parsed.isoformat()


def _parse_json_body(raw_body: bytes) -> dict[str, Any]:
    if not raw_body:
        return {}
    try:
        parsed = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON request body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object")
    return parsed
