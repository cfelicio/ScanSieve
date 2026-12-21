"""Smart image-state detection (B&W silver scans & uninverted negatives) inside frame crops."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from scansieve.imaging.color import to_srgb_uint8
from scansieve.imaging.geometry import FrameGeometry

UNINVERTED_NEGATIVE_REASON = "uninverted_negative"


@dataclass(frozen=True, slots=True)
class ImageStateResult:
    """Classification of an inner frame crop's monochrome and inversion state."""

    is_bw: bool
    is_uninverted_neg: bool
    chroma_median: float
    chroma_p95: float
    confidence: float
    review_reasons: tuple[str, ...] = ()


def _extract_inner_crop_f32(
    img_rgb: np.ndarray,
    frame_geom: FrameGeometry,
    icc_bytes: bytes | None = None,
    max_edge: int = 400,
) -> np.ndarray:
    """Slice strictly inside the detected frame crop and convert to color-managed sRGB float32."""
    h, w = img_rgb.shape[:2]
    x0 = max(0, min(w - 1, int(round(frame_geom.crop_x * w))))
    y0 = max(0, min(h - 1, int(round(frame_geom.crop_y * h))))
    x1 = max(x0 + 1, min(w, int(round((frame_geom.crop_x + frame_geom.crop_w) * w))))
    y1 = max(y0 + 1, min(h, int(round((frame_geom.crop_y + frame_geom.crop_h) * h))))

    crop = img_rgb[y0:y1, x0:x1]
    ch_h, ch_w = crop.shape[:2]
    long_edge = max(ch_h, ch_w)
    if long_edge > max_edge:
        scale = max_edge / float(long_edge)
        crop = cv2.resize(
            crop,
            (max(1, int(round(ch_w * scale))), max(1, int(round(ch_h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    if icc_bytes:
        srgb_pil = to_srgb_uint8(crop, icc_bytes)
        return np.asarray(srgb_pil, dtype=np.float32) / 255.0

    if crop.ndim == 2:
        crop = np.stack([crop, crop, crop], axis=-1)
    elif crop.shape[2] == 1:
        c0 = crop[..., 0]
        crop = np.stack([c0, c0, c0], axis=-1)
    else:
        crop = crop[..., :3]

    if crop.dtype == np.uint16:
        return crop.astype(np.float32) / 65535.0
    if crop.dtype == np.uint8:
        return crop.astype(np.float32) / 255.0
    return np.clip(crop.astype(np.float32, copy=False), 0.0, 1.0)


def detect_bw_state(crop_srgb_f32: np.ndarray) -> tuple[bool, float, float]:
    """Classify monochrome / sepia-neutral silver scans using CIELAB chroma percentiles."""
    lab = cv2.cvtColor(np.clip(crop_srgb_f32, 0.0, 1.0), cv2.COLOR_RGB2Lab)
    a_ch = lab[..., 1]
    b_ch = lab[..., 2]

    chroma = np.hypot(a_ch, b_ch)
    chroma_median = float(np.median(chroma))
    chroma_p95 = float(np.percentile(chroma, 95))

    # Centered chroma detects monochrome prints with a slight uniform warm/cool cast
    centered_a = a_ch - float(np.median(a_ch))
    centered_b = b_ch - float(np.median(b_ch))
    centered_chroma_p95 = float(np.percentile(np.hypot(centered_a, centered_b), 95))

    is_neutral_bw = chroma_p95 < 8.5 and chroma_median < 4.5
    is_tinted_silver = (
        centered_chroma_p95 < 4.5 and chroma_p95 < 15.0 and chroma_median < 11.0
    )
    return (is_neutral_bw or is_tinted_silver), chroma_median, chroma_p95


def detect_uninverted_negative(crop_srgb_f32: np.ndarray, *, is_bw: bool) -> bool:
    """Detect stray uninverted orange-mask color negatives or uninverted B&W negatives."""
    r = crop_srgb_f32[..., 0]
    g = crop_srgb_f32[..., 1]
    b = crop_srgb_f32[..., 2]

    # 1. Orange-mask C-41 color negative characteristics:
    #    - Clear film base (brightest pixels in the uninverted scan) has strong R > G > B dominance.
    #    - Dominance persists across almost the entire image (even dense scene highlights retain orange cast).
    if not is_bw:
        r_p90 = float(np.percentile(r, 90))
        g_p90 = float(np.percentile(g, 90))
        b_p90 = float(np.percentile(b, 90))

        r_med = float(np.median(r))
        g_med = float(np.median(g))
        b_med = float(np.median(b))

        frac_rgb_ordered = float(np.mean((r > g + 0.02) & (g > b + 0.015)))
        frac_r_over_b = float(np.mean((r - b) > 0.06))

        orange_base = (
            r_p90 > g_p90 > b_p90
            and (r_p90 - b_p90) > 0.18
            and (r_p90 / max(b_p90, 0.01)) > 1.7
            and (g_p90 / max(b_p90, 0.01)) > 1.2
        )
        pervasive_mask = (
            r_med > g_med > b_med
            and (r_med - b_med) > 0.12
            and frac_rgb_ordered > 0.80
            and frac_r_over_b > 0.88
        )
        # Also verify luminance profile is consistent with uninverted negative (elevated blue/green floor
        # or brightest region is predominantly orange rather than neutral white highlights).
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        bright_mask = lum >= float(np.percentile(lum, 85))
        bright_rb_ratio = float(
            np.median(r[bright_mask]) / max(float(np.median(b[bright_mask])), 0.01)
        )
        if orange_base and pervasive_mask and bright_rb_ratio > 1.6:
            return True

    # 2. Uninverted B&W negative hints:
    #    - Clear film base produces a bright, negatively-skewed luminance distribution
    #      with an elevated floor (no true deep black shadows) and majority bright pixels.
    if is_bw:
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        p05 = float(np.percentile(lum, 5))
        p50 = float(np.percentile(lum, 50))
        p90 = float(np.percentile(lum, 90))
        p95 = float(np.percentile(lum, 95))
        frac_bright = float(np.mean(lum > 0.55))
        neg_skew = (p95 - p50) < (p50 - p05) * 0.85

        if p50 > 0.58 and p90 > 0.74 and p05 > 0.14 and frac_bright > 0.58 and neg_skew:
            return True

    return False


def detect_image_state(
    img_rgb: np.ndarray,
    frame_geom: FrameGeometry,
    icc_bytes: bytes | None = None,
) -> ImageStateResult:
    """Analyze B&W and uninverted-negative state strictly inside the inner frame crop."""
    crop_f32 = _extract_inner_crop_f32(img_rgb, frame_geom, icc_bytes=icc_bytes)
    is_bw, chroma_med, chroma_p95 = detect_bw_state(crop_f32)
    is_uninverted_neg = detect_uninverted_negative(crop_f32, is_bw=is_bw)

    reasons: tuple[str, ...] = (
        (UNINVERTED_NEGATIVE_REASON,) if is_uninverted_neg else ()
    )
    confidence = 0.92 if (is_bw or is_uninverted_neg) else 0.88
    return ImageStateResult(
        is_bw=is_bw,
        is_uninverted_neg=is_uninverted_neg,
        chroma_median=round(chroma_med, 3),
        chroma_p95=round(chroma_p95, 3),
        confidence=confidence,
        review_reasons=reasons,
    )
