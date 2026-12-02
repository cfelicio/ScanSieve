"""Thread-safe proxy memory cache, live preview renderer, and thumbnail cache."""

from __future__ import annotations

import io
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from scansieve.config import AppPaths, THUMB_JPEG_QUALITY, THUMB_MAX_EDGE
from scansieve.imaging.color import get_srgb_icc_bytes, load_proxy_image, to_srgb_uint8
from scansieve.imaging.geometry import FrameGeometry
from scansieve.imaging.loader import load_full_image
from scansieve.imaging.pipeline import FrameRecipe, apply_geometry_f32, apply_recipe


class ProxyMemoryCache:
    """Bounded thread-safe LRU cache of 16-bit working proxy arrays."""

    def __init__(self, max_entries: int = 10) -> None:
        self._max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()

    def get_source_image(self, source_file_id: int, proxy_path: Path | None, abs_path: Path) -> np.ndarray:
        """Return cached 16-bit working proxy (or load full image as fallback)."""
        target_path: Path | None = None
        if proxy_path is not None and proxy_path.is_file():
            target_path = proxy_path
        elif abs_path.is_file():
            target_path = abs_path

        if target_path is None:
            raise FileNotFoundError(f"Neither proxy nor source file is accessible for source {source_file_id}")

        try:
            mtime_ns = int(target_path.stat().st_mtime_ns)
        except OSError:
            mtime_ns = 0
        key = (source_file_id, mtime_ns)

        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached

        if proxy_path is not None and target_path == proxy_path:
            arr = load_proxy_image(proxy_path)
        else:
            arr, _ = load_full_image(abs_path)

        with self._lock:
            # Drop stale mtime entries for same source_file_id
            for old_key in [k for k in self._entries if k[0] == source_file_id and k != key]:
                self._entries.pop(old_key, None)
            self._entries[key] = arr
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return arr

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def _to_f32(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        c0 = arr[..., 0]
        rgb = np.stack([c0, c0, c0], axis=-1)
    else:
        raise ValueError(f"Unsupported image shape: {arr.shape}")

    if rgb.dtype == np.uint16:
        return rgb.astype(np.float32) / 65535.0
    if rgb.dtype == np.uint8:
        return rgb.astype(np.float32) / 255.0
    return np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)


def _resize_max_edge_f32(arr_f32: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = arr_f32.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return arr_f32
    scale = max_edge / float(long_edge)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(arr_f32, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _encode_srgb_jpeg_from_f32(
    arr_f32: np.ndarray,
    icc_bytes: bytes | None,
    *,
    quality: int = 90,
) -> bytes:
    u16 = np.clip(np.round(np.clip(arr_f32, 0.0, 1.0) * 65535.0), 0, 65535).astype(np.uint16)
    pil_img: Image.Image = to_srgb_uint8(u16, icc_bytes)
    buf = io.BytesIO()
    pil_img.save(
        buf,
        format="JPEG",
        quality=quality,
        optimize=True,
        icc_profile=get_srgb_icc_bytes(),
    )
    return buf.getvalue()


def render_frame_jpeg(
    paths: AppPaths,
    cache: ProxyMemoryCache,
    frame_row: Any,
    *,
    mode: str = "after",
    recipe_override: FrameRecipe | None = None,
    geom_override: FrameGeometry | None = None,
    is_bw_override: bool | None = None,
    max_edge: int | None = None,
    jpeg_quality: int = 90,
) -> bytes:
    """Render Before or After sRGB JPEG from the 16-bit proxy using the shared pipeline."""
    proxy_rel = frame_row["proxy_rel_path"]
    proxy_abs = (paths.data_dir / proxy_rel) if proxy_rel else None
    abs_path = Path(str(frame_row["abs_path_norm"]))

    src_arr = cache.get_source_image(int(frame_row["source_file_id"]), proxy_abs, abs_path)
    f32 = _to_f32(src_arr)

    geom = geom_override or FrameGeometry(
        frame_index=int(frame_row["frame_index"]),
        crop_x=float(frame_row["crop_x"]),
        crop_y=float(frame_row["crop_y"]),
        crop_w=float(frame_row["crop_w"]),
        crop_h=float(frame_row["crop_h"]),
        deskew_deg=float(frame_row["deskew_deg"]),
        crop_confidence=float(frame_row["crop_confidence"]),
        rotation_deg=int(frame_row["rotation_deg"]),
    )
    out_f32 = apply_geometry_f32(f32, geom)

    if mode == "after":
        recipe = recipe_override or FrameRecipe.from_json_str(frame_row["recipe_json"])
        is_bw = bool(frame_row["is_bw"]) if is_bw_override is None else is_bw_override
        out_f32 = apply_recipe(out_f32, recipe, is_bw=is_bw)

    if max_edge is not None:
        out_f32 = _resize_max_edge_f32(out_f32, max_edge)

    icc_raw = frame_row["icc_bytes"]
    icc_bytes = bytes(icc_raw) if icc_raw is not None else None
    return _encode_srgb_jpeg_from_f32(out_f32, icc_bytes, quality=jpeg_quality)


def thumb_path_for_frame(paths: AppPaths, frame_id: int) -> Path:
    return paths.thumbs_dir / f"frame_{frame_id}.jpg"


_thumb_locks_guard = threading.Lock()
_thumb_locks: dict[int, threading.Lock] = {}
_thumb_generations: dict[int, int] = {}


def _get_thumb_lock(frame_id: int) -> threading.Lock:
    with _thumb_locks_guard:
        lock = _thumb_locks.get(frame_id)
        if lock is None:
            lock = threading.Lock()
            _thumb_locks[frame_id] = lock
        return lock


def invalidate_thumbnail(paths: AppPaths, frame_id: int) -> None:
    lock = _get_thumb_lock(frame_id)
    with lock:
        _thumb_generations[frame_id] = _thumb_generations.get(frame_id, 0) + 1
        path = thumb_path_for_frame(paths, frame_id)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def invalidate_thumbnails(paths: AppPaths, frame_ids: list[int]) -> None:
    for fid in frame_ids:
        invalidate_thumbnail(paths, fid)


def get_or_build_thumbnail(
    paths: AppPaths,
    cache: ProxyMemoryCache,
    frame_row: Any,
) -> bytes:
    """Serve cached cropped sRGB thumbnail JPEG or build it atomically on demand."""
    frame_id = int(frame_row["id"])
    tpath = thumb_path_for_frame(paths, frame_id)
    lock = _get_thumb_lock(frame_id)
    with lock:
        if tpath.is_file():
            try:
                return tpath.read_bytes()
            except OSError:
                pass
        gen_before = _thumb_generations.get(frame_id, 0)

    jpeg_bytes = render_frame_jpeg(
        paths,
        cache,
        frame_row,
        mode="after",
        max_edge=THUMB_MAX_EDGE,
        jpeg_quality=THUMB_JPEG_QUALITY,
    )

    with lock:
        if _thumb_generations.get(frame_id, 0) == gen_before:
            tpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = tpath.with_name(f".{tpath.name}.{threading.get_ident()}.tmp")
            try:
                tmp.write_bytes(jpeg_bytes)
                tmp.replace(tpath)
            finally:
                tmp.unlink(missing_ok=True)
    return jpeg_bytes
