"""Thread-safe proxy memory cache, live preview renderer, and thumbnail cache."""

from __future__ import annotations

import io
import logging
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

logger = logging.getLogger(__name__)

_CacheKey = tuple[int, int, int, bool]


class ProxyMemoryCache:
    """Bounded thread-safe LRU cache of 16-bit working proxy arrays with single-flight loading."""

    def __init__(self, max_entries: int = 10) -> None:
        self._max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._entries: OrderedDict[_CacheKey, np.ndarray] = OrderedDict()
        self._inflight: dict[_CacheKey, threading.Lock] = {}

    def get_source_image(
        self, source_file_id: int, proxy_path: Path | None, abs_path: Path
    ) -> np.ndarray:
        """Return cached 16-bit working proxy (or load full image as fallback)."""
        is_proxy = False
        target_path: Path | None = None
        if proxy_path is not None and proxy_path.is_file():
            target_path = proxy_path
            is_proxy = True
        elif abs_path.is_file():
            target_path = abs_path

        if target_path is None:
            raise FileNotFoundError(
                f"Neither proxy nor source file is accessible for source {source_file_id}"
            )

        try:
            st = target_path.stat()
            mtime_ns = int(st.st_mtime_ns)
            file_size = int(st.st_size)
        except OSError:
            mtime_ns = 0
            file_size = 0
        key: _CacheKey = (source_file_id, mtime_ns, file_size, is_proxy)

        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached
            load_lock = self._inflight.get(key)
            if load_lock is None:
                load_lock = threading.Lock()
                self._inflight[key] = load_lock

        with load_lock:
            with self._lock:
                cached = self._entries.get(key)
                if cached is not None:
                    self._entries.move_to_end(key)
                    return cached

            try:
                if is_proxy and proxy_path is not None:
                    try:
                        arr = load_proxy_image(proxy_path)
                    except Exception as exc:
                        if not abs_path.is_file():
                            raise
                        logger.warning(
                            "Proxy %s failed to load (%s); falling back to source",
                            proxy_path,
                            exc,
                        )
                        arr, _ = load_full_image(abs_path)
                else:
                    arr, _ = load_full_image(abs_path)

                with self._lock:
                    for old_key in [
                        k for k in self._entries if k[0] == source_file_id and k != key
                    ]:
                        self._entries.pop(old_key, None)
                    self._entries[key] = arr
                    self._entries.move_to_end(key)
                    while len(self._entries) > self._max_entries:
                        self._entries.popitem(last=False)
                return arr
            finally:
                with self._lock:
                    if self._inflight.get(key) is load_lock:
                        self._inflight.pop(key, None)

    def evict_sources(self, source_file_ids: list[int]) -> None:
        """Evict cached proxies for specific source_file IDs without flushing other roots."""
        drop = set(source_file_ids)
        if not drop:
            return
        with self._lock:
            for k in [k for k in self._entries if k[0] in drop]:
                self._entries.pop(k, None)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._inflight.clear()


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
    pil_img: Image.Image = to_srgb_uint8(arr_f32, icc_bytes)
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

    src_arr = cache.get_source_image(
        int(frame_row["source_file_id"]), proxy_abs, abs_path
    )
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


def thumb_path_for_frame(
    paths: AppPaths, frame_id: int, *, revision: int | None = None
) -> Path:
    if revision is not None:
        return paths.thumbs_dir / f"frame_{frame_id}_r{revision}.jpg"
    return paths.thumbs_dir / f"frame_{frame_id}.jpg"


def _unlink_frame_thumbs(
    paths: AppPaths, frame_id: int, *, keep: Path | None = None
) -> None:
    if not paths.thumbs_dir.is_dir():
        return
    for pattern in (f"frame_{frame_id}.jpg", f"frame_{frame_id}_r*.jpg"):
        for candidate in paths.thumbs_dir.glob(pattern):
            if keep is not None and candidate == keep:
                continue
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass


class _ThumbState:
    def __init__(self) -> None:
        self.locks: dict[int, threading.Lock] = {}
        self.generations: dict[int, int] = {}


_thumb_states_guard = threading.Lock()
_thumb_states: dict[Path, _ThumbState] = {}


def _get_thumb_state(paths: AppPaths) -> _ThumbState:
    key = paths.thumbs_dir.resolve()
    with _thumb_states_guard:
        state = _thumb_states.get(key)
        if state is None:
            state = _ThumbState()
            _thumb_states[key] = state
        return state


def _get_thumb_lock(
    paths: AppPaths, frame_id: int
) -> tuple[_ThumbState, threading.Lock]:
    state = _get_thumb_state(paths)
    with _thumb_states_guard:
        lock = state.locks.get(frame_id)
        if lock is None:
            lock = threading.Lock()
            state.locks[frame_id] = lock
        return state, lock


def invalidate_thumbnail(
    paths: AppPaths, frame_id: int, *, evict_state: bool = False
) -> None:
    state, lock = _get_thumb_lock(paths, frame_id)
    with lock:
        state.generations[frame_id] = state.generations.get(frame_id, 0) + 1
        _unlink_frame_thumbs(paths, frame_id)
    if evict_state:
        with _thumb_states_guard:
            state.locks.pop(frame_id, None)
            state.generations.pop(frame_id, None)


def invalidate_thumbnails(
    paths: AppPaths, frame_ids: list[int], *, evict_state: bool = False
) -> None:
    for fid in frame_ids:
        invalidate_thumbnail(paths, fid, evict_state=evict_state)


def get_or_build_thumbnail(
    paths: AppPaths,
    cache: ProxyMemoryCache,
    frame_row: Any,
) -> bytes:
    """Serve cached cropped sRGB thumbnail JPEG keyed by revision, building atomically on demand."""
    frame_id = int(frame_row["id"])
    revision = int(frame_row["revision"]) if "revision" in frame_row.keys() else None
    tpath = thumb_path_for_frame(paths, frame_id, revision=revision)
    state, lock = _get_thumb_lock(paths, frame_id)
    with lock:
        if tpath.is_file():
            try:
                return tpath.read_bytes()
            except OSError:
                pass
        gen_before = state.generations.get(frame_id, 0)

    jpeg_bytes = render_frame_jpeg(
        paths,
        cache,
        frame_row,
        mode="after",
        max_edge=THUMB_MAX_EDGE,
        jpeg_quality=THUMB_JPEG_QUALITY,
    )

    with lock:
        if state.generations.get(frame_id, 0) == gen_before:
            tpath.parent.mkdir(parents=True, exist_ok=True)
            tmp = tpath.with_name(f".{tpath.name}.{threading.get_ident()}.tmp")
            try:
                tmp.write_bytes(jpeg_bytes)
                tmp.replace(tpath)
                _unlink_frame_thumbs(paths, frame_id, keep=tpath)
            finally:
                tmp.unlink(missing_ok=True)
    return jpeg_bytes
