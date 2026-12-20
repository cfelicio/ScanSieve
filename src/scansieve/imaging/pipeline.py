"""Shared 16-bit / float32 tonal, inversion, and geometry rendering pipeline."""

from __future__ import annotations

import io
import math

import cv2
import numpy as np
from pydantic import BaseModel, Field

from scansieve.imaging.color import get_srgb_icc_bytes, to_srgb_uint8
from scansieve.imaging.geometry import FrameGeometry


class FrameRecipe(BaseModel):
    """Serializable tonal and negative-inversion recipe stored in frames.recipe_json."""

    invert_negative: bool = False
    auto_levels: bool = True
    clip_low_pct: float = Field(default=0.1, ge=0.0, le=2.0)
    clip_high_pct: float = Field(default=0.1, ge=0.0, le=2.0)
    auto_wb: bool = False
    wb_strength: float = Field(default=0.5, ge=0.0, le=1.0)
    exposure_ev: float = Field(default=0.0, ge=-3.0, le=3.0)
    contrast: float = Field(default=0.0, ge=-1.0, le=1.0)
    warmth: float = Field(default=0.0, ge=-1.0, le=1.0)
    tint: float = Field(default=0.0, ge=-1.0, le=1.0)
    saturation: float = Field(default=0.0, ge=-1.0, le=1.0)

    @classmethod
    def from_json_str(cls, raw_json: str | None) -> FrameRecipe:
        """Parse recipe JSON cleanly, filling defaults for legacy '{}' rows."""
        if not raw_json or raw_json.strip() in ("", "{}"):
            return cls()
        return cls.model_validate_json(raw_json)


def _to_float32_rgb(img_rgb: np.ndarray) -> tuple[np.ndarray, np.dtype]:
    """Convert uint16, uint8, or float32 image to float32 [0.0, 1.0] RGB, returning original dtype."""
    orig_dtype = img_rgb.dtype
    if img_rgb.ndim == 2:
        rgb = np.stack([img_rgb, img_rgb, img_rgb], axis=-1)
    elif img_rgb.ndim == 3 and img_rgb.shape[2] >= 3:
        rgb = img_rgb[..., :3]
    elif img_rgb.ndim == 3 and img_rgb.shape[2] == 1:
        c0 = img_rgb[..., 0]
        rgb = np.stack([c0, c0, c0], axis=-1)
    else:
        raise ValueError(f"Unsupported image shape for rendering: {img_rgb.shape}")

    if orig_dtype == np.uint16:
        return rgb.astype(np.float32) / 65535.0, orig_dtype
    if orig_dtype == np.uint8:
        return rgb.astype(np.float32) / 255.0, orig_dtype
    if np.issubdtype(orig_dtype, np.floating):
        return np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0), np.dtype(np.float32)
    raise TypeError(f"Unsupported pixel dtype for rendering: {orig_dtype}")


def _from_float32_rgb(arr_f32: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    """Clamp [0.0, 1.0] float32 RGB and convert back to target_dtype."""
    clamped = np.clip(arr_f32, 0.0, 1.0)
    if target_dtype == np.uint16:
        return np.clip(np.round(clamped * 65535.0), 0, 65535).astype(np.uint16)
    if target_dtype == np.uint8:
        return np.clip(np.round(clamped * 255.0), 0, 255).astype(np.uint8)
    return clamped.astype(np.float32, copy=False)


def apply_geometry_f32(img_f32: np.ndarray, frame_geom: FrameGeometry) -> np.ndarray:
    """Step 1: Crop to normalized bounds, apply border-safe fine deskew, and lossless 90° rotation."""
    h, w = img_f32.shape[:2]
    cx_norm = float(np.clip(frame_geom.crop_x, 0.0, 1.0))
    cy_norm = float(np.clip(frame_geom.crop_y, 0.0, 1.0))
    cw_norm = float(np.clip(frame_geom.crop_w, 0.0, 1.0 - cx_norm))
    ch_norm = float(np.clip(frame_geom.crop_h, 0.0, 1.0 - cy_norm))

    x0 = max(0, min(w - 1, int(round(cx_norm * w))))
    y0 = max(0, min(h - 1, int(round(cy_norm * h))))
    cw = max(1, min(w - x0, int(round(cw_norm * w))))
    ch = max(1, min(h - y0, int(round(ch_norm * h))))
    x1 = x0 + cw
    y1 = y0 + ch

    deskew = float(frame_geom.deskew_deg)
    if abs(deskew) > 1e-4:
        # Rotate a tight padded ROI around the crop center computed from rotation geometry
        # so surrounding pixels fill rotated corners without allocating the whole full-res image.
        rad = abs(math.radians(deskew))
        cos_a = math.cos(rad)
        sin_a = math.sin(rad)
        pad_x = max(2, int(math.ceil(0.5 * (cw * (cos_a - 1.0) + ch * sin_a))) + 4)
        pad_y = max(2, int(math.ceil(0.5 * (ch * (cos_a - 1.0) + cw * sin_a))) + 4)
        rx0 = max(0, x0 - pad_x)
        ry0 = max(0, y0 - pad_y)
        rx1 = min(w, x1 + pad_x)
        ry1 = min(h, y1 + pad_y)
        roi = img_f32[ry0:ry1, rx0:rx1]

        center_in_roi = ((x0 + cw * 0.5) - rx0, (y0 + ch * 0.5) - ry0)
        mat = cv2.getRotationMatrix2D(center_in_roi, deskew, 1.0)
        rotated_roi = cv2.warpAffine(
            roi,
            mat,
            (rx1 - rx0, ry1 - ry0),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        sx0 = x0 - rx0
        sy0 = y0 - ry0
        cropped = np.clip(rotated_roi[sy0 : sy0 + ch, sx0 : sx0 + cw], 0.0, 1.0)
    else:
        cropped = img_f32[y0:y1, x0:x1]

    rot = int(frame_geom.rotation_deg) % 360
    if rot == 90:
        cropped = np.rot90(cropped, k=-1)
    elif rot == 180:
        cropped = np.rot90(cropped, k=2)
    elif rot == 270:
        cropped = np.rot90(cropped, k=1)

    return np.ascontiguousarray(cropped, dtype=np.float32)


def _invert_negative_f32(img_f32: np.ndarray, *, is_bw: bool) -> np.ndarray:
    """Step 2: Linear-space per-channel Dmin film-base normalization + density inversion + gamma."""
    lin = np.power(np.clip(img_f32, 1e-5, 1.0), 2.2)

    # Sample border-aware / highlight film base (Dmin = brightest uninverted negative values).
    if is_bw:
        dmin_scalar = max(float(np.percentile(lin, 99.0)), 1e-4)
        norm = np.clip(lin / dmin_scalar, 1e-5, 1.0)
    else:
        dmin = np.maximum(np.percentile(lin, 99.0, axis=(0, 1)).astype(np.float32), 1e-4)
        norm = np.clip(lin / dmin[None, None, :], 1e-5, 1.0)

    # Optical density above film base: D = -log10(T / T_base)
    density = -np.log10(norm)
    if is_bw:
        dmax = max(float(np.percentile(density, 99.5)), 1e-3)
        pos_lin = np.clip(density / dmax, 0.0, 1.0)
    else:
        dmax = np.maximum(np.percentile(density, 99.5, axis=(0, 1)).astype(np.float32), 1e-3)
        pos_lin = np.clip(density / dmax[None, None, :], 0.0, 1.0)

    # Gamma curve back to working display space
    return np.power(pos_lin, 1.0 / 2.2).astype(np.float32, copy=False)


def _auto_levels_f32(img_f32: np.ndarray, recipe: FrameRecipe, *, is_bw: bool) -> np.ndarray:
    """Step 3: Luminance-linked or WB-blended per-channel percentile stretch."""
    low_pct = float(recipe.clip_low_pct)
    high_pct = 100.0 - float(recipe.clip_high_pct)

    lum = 0.2126 * img_f32[..., 0] + 0.7152 * img_f32[..., 1] + 0.0722 * img_f32[..., 2]
    lum_lo = float(np.percentile(lum, low_pct))
    lum_hi = float(np.percentile(lum, high_pct))
    if (lum_hi - lum_lo) > 1e-4:
        linked = np.clip((img_f32 - lum_lo) / (lum_hi - lum_lo), 0.0, 1.0)
    else:
        linked = img_f32

    if recipe.auto_wb and not is_bw and recipe.wb_strength > 0.0:
        ch_lo = np.percentile(img_f32, low_pct, axis=(0, 1)).astype(np.float32)
        ch_hi = np.percentile(img_f32, high_pct, axis=(0, 1)).astype(np.float32)
        span = ch_hi - ch_lo
        safe_span = np.where(span > 1e-4, span, 1.0)
        per_ch = np.where(
            span[None, None, :] > 1e-4,
            np.clip((img_f32 - ch_lo[None, None, :]) / safe_span[None, None, :], 0.0, 1.0),
            img_f32,
        )
        alpha = float(recipe.wb_strength)
        return np.clip((1.0 - alpha) * linked + alpha * per_ch, 0.0, 1.0)

    return linked


def _apply_manual_adjustments_f32(
    img_f32: np.ndarray,
    recipe: FrameRecipe,
    *,
    is_bw: bool,
) -> np.ndarray:
    """Step 4: Apply exposure EV, S-curve contrast, warmth/tint gains, and saturation."""
    out = img_f32

    if abs(recipe.exposure_ev) > 1e-6:
        ev_mul = float(2.0 ** (recipe.exposure_ev / 2.2))
        out = np.clip(out * ev_mul, 0.0, 1.0)

    if abs(recipe.contrast) > 1e-6:
        if recipe.contrast > 0.0:
            gain = 1.0 + 4.0 * float(recipe.contrast)
            denom = 2.0 * math.tanh(0.5 * gain)
            out = np.tanh(gain * (out - 0.5)) / denom + 0.5
        else:
            scale = 1.0 + 0.65 * float(recipe.contrast)
            out = 0.5 + (out - 0.5) * scale
        out = np.clip(out, 0.0, 1.0)

    if not is_bw and (abs(recipe.warmth) > 1e-6 or abs(recipe.tint) > 1e-6):
        w_val = float(recipe.warmth)
        t_val = float(recipe.tint)
        gains = np.array(
            [
                1.0 + 0.18 * w_val + 0.08 * t_val,
                1.0 - 0.14 * t_val,
                1.0 - 0.18 * w_val + 0.08 * t_val,
            ],
            dtype=np.float32,
        )
        out = np.clip(out * gains[None, None, :], 0.0, 1.0)

    lum = (
        0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    )[..., None]
    if is_bw:
        out = np.repeat(lum, 3, axis=-1)
    elif abs(recipe.saturation) > 1e-6:
        sat_scale = 1.0 + float(recipe.saturation)
        out = np.clip(lum + (out - lum) * sat_scale, 0.0, 1.0)

    return out


def apply_recipe(
    img_float32: np.ndarray,
    recipe: FrameRecipe,
    *,
    is_bw: bool = False,
) -> np.ndarray:
    """Apply Steps 2–5 of the shared float32 [0.0, 1.0] tonal/inversion pipeline."""
    out = np.clip(img_float32.astype(np.float32, copy=False), 0.0, 1.0)
    if recipe.invert_negative:
        out = _invert_negative_f32(out, is_bw=is_bw)
    if recipe.auto_levels:
        out = _auto_levels_f32(out, recipe, is_bw=is_bw)
    out = _apply_manual_adjustments_f32(out, recipe, is_bw=is_bw)
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def render_frame(
    img_rgb: np.ndarray,
    frame_geom: FrameGeometry,
    recipe: FrameRecipe,
    *,
    is_bw: bool = False,
) -> np.ndarray:
    """Render full-res uint16 or proxy image identically via float32 crop/deskew/rotate + recipe."""
    f32, orig_dtype = _to_float32_rgb(img_rgb)
    cropped_f32 = apply_geometry_f32(f32, frame_geom)
    toned_f32 = apply_recipe(cropped_f32, recipe, is_bw=is_bw)
    return _from_float32_rgb(toned_f32, orig_dtype)


def _encode_srgb_jpeg(arr: np.ndarray, icc_bytes: bytes | None, quality: int = 90) -> bytes:
    pil_img = to_srgb_uint8(arr, icc_bytes)
    buf = io.BytesIO()
    pil_img.save(
        buf,
        format="JPEG",
        quality=quality,
        optimize=True,
        icc_profile=get_srgb_icc_bytes(),
    )
    return buf.getvalue()


def compute_before_after(
    proxy_u16: np.ndarray,
    frame_geom: FrameGeometry,
    recipe: FrameRecipe,
    icc_bytes: bytes | None,
    is_bw: bool = False,
    *,
    jpeg_quality: int = 90,
) -> tuple[bytes, bytes]:
    """Return (before_jpeg_bytes, after_jpeg_bytes) color-managed to sRGB."""
    f32, orig_dtype = _to_float32_rgb(proxy_u16)
    before_f32 = apply_geometry_f32(f32, frame_geom)
    after_f32 = apply_recipe(before_f32, recipe, is_bw=is_bw)

    before_arr = _from_float32_rgb(before_f32, orig_dtype)
    after_arr = _from_float32_rgb(after_f32, orig_dtype)

    return (
        _encode_srgb_jpeg(before_arr, icc_bytes, quality=jpeg_quality),
        _encode_srgb_jpeg(after_arr, icc_bytes, quality=jpeg_quality),
    )
