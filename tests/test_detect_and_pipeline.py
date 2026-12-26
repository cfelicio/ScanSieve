"""Tests for B&W/negative state detection and the shared 16-bit float32 render pipeline."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from scansieve.imaging.detect import UNINVERTED_NEGATIVE_REASON, detect_image_state
from scansieve.imaging.geometry import FrameGeometry
from scansieve.imaging.pipeline import (
    FrameRecipe,
    apply_geometry_f32,
    apply_recipe,
    compute_before_after,
    from_float32_rgb,
    to_float32_rgb,
)
from tests.test_loader import build_synthetic_adobe_rgb_icc


def _render_via_pipeline(
    img_rgb: np.ndarray,
    frame_geom: FrameGeometry,
    recipe: FrameRecipe,
    *,
    is_bw: bool = False,
) -> np.ndarray:
    f32, orig_dtype = to_float32_rgb(img_rgb)
    cropped_f32 = apply_geometry_f32(f32, frame_geom)
    toned_f32 = apply_recipe(cropped_f32, recipe, is_bw=is_bw)
    return from_float32_rgb(toned_f32, orig_dtype)


def test_bw_silver_detection_neutral_and_tinted() -> None:
    # Pure neutral B&W gradient with slight dark border (border must be ignored)
    h, w = 300, 450
    canvas = np.full((h, w, 3), 1000, dtype=np.uint16)
    canvas[:, :20, 0] = (
        50000  # Colorful fake border outside crop to prove inner-crop isolation!
    )
    grad = np.linspace(4000, 60000, (w - 40), dtype=np.uint16)[None, :]
    bw_inner = np.repeat(grad, h - 40, axis=0)
    canvas[20 : h - 20, 20 : w - 20] = np.stack([bw_inner, bw_inner, bw_inner], axis=-1)

    geom = FrameGeometry(
        crop_x=20 / w, crop_y=20 / h, crop_w=(w - 40) / w, crop_h=(h - 40) / h
    )
    state = detect_image_state(canvas, geom)
    assert state.is_bw is True
    assert state.is_uninverted_neg is False
    assert state.chroma_p95 < 8.5

    # Warm-tinted silver print (slight uniform sepia warmth)
    tinted = canvas.copy()
    tinted[20 : h - 20, 20 : w - 20, 0] = np.clip(
        bw_inner.astype(np.int32) + 2500, 0, 65535
    ).astype(np.uint16)
    tinted[20 : h - 20, 20 : w - 20, 2] = np.clip(
        bw_inner.astype(np.int32) - 2000, 0, 65535
    ).astype(np.uint16)
    tinted_state = detect_image_state(tinted, geom)
    assert tinted_state.is_bw is True


def test_color_photo_not_classified_as_bw_or_negative() -> None:
    h, w = 240, 360
    yy = np.linspace(0.1, 0.9, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.1, 0.9, w, dtype=np.float32)[None, :]
    r = np.clip(0.8 * xx + 0.1 * yy, 0.05, 0.95)
    g = np.clip(0.7 * (1.0 - xx) + 0.2 * yy, 0.05, 0.95)
    b = np.clip(0.85 * (1.0 - yy) + 0.1 * xx, 0.05, 0.95)
    color_u16 = (np.stack([r, g, b], axis=-1) * 65535.0).astype(np.uint16)

    state = detect_image_state(color_u16, FrameGeometry())
    assert state.is_bw is False
    assert state.is_uninverted_neg is False


def test_orange_mask_uninverted_negative_detection_and_inversion() -> None:
    # Build a positive test scene (dark shadow patch, midtone gray patch, bright sky patch)
    h, w = 240, 360
    pos = np.full((h, w, 3), 0.45, dtype=np.float32)
    pos[:80, :] = [
        0.05,
        0.05,
        0.06,
    ]  # Deep shadow -> becomes bright orange mask on negative
    pos[80:160, :] = [0.40, 0.45, 0.50]  # Midtone
    pos[160:, :] = [
        0.88,
        0.85,
        0.80,
    ]  # Bright highlight -> becomes dense dark on negative

    # Simulate physical C-41 orange-mask negative transmittance: base * 10^(-1.2 * pos_lin)
    pos_lin = np.power(pos, 2.2)
    orange_base = np.array([0.85, 0.48, 0.20], dtype=np.float32)
    neg_lin = orange_base[None, None, :] * np.power(10.0, -1.25 * pos_lin)
    neg_gamma = np.clip(np.power(neg_lin, 1.0 / 2.2), 0.0, 1.0)
    neg_u16 = (neg_gamma * 65535.0).astype(np.uint16)

    geom = FrameGeometry()
    state = detect_image_state(neg_u16, geom)
    assert state.is_bw is False
    assert state.is_uninverted_neg is True
    assert UNINVERTED_NEGATIVE_REASON in state.review_reasons

    # Render with invert_negative=True -> top shadow region must become dark, bottom highlight bright
    recipe = FrameRecipe(
        invert_negative=True, auto_levels=True, auto_wb=True, wb_strength=0.8
    )
    inverted_u16 = _render_via_pipeline(neg_u16, geom, recipe, is_bw=False)
    assert inverted_u16.dtype == np.uint16

    shadow_mean = float(inverted_u16[:80, :].mean()) / 65535.0
    mid_mean = float(inverted_u16[80:160, :].mean()) / 65535.0
    hi_mean = float(inverted_u16[160:, :].mean()) / 65535.0
    assert shadow_mean < mid_mean < hi_mean
    assert shadow_mean < 0.15
    assert hi_mean > 0.75


def test_uninverted_bw_negative_detection() -> None:
    # Negative-skewed bright B&W negative with clear film base around ~0.82 and dense highlights ~0.24
    h, w = 240, 360
    rng = np.random.default_rng(12)
    # 70% bright base/midtones [0.60..0.85], 30% denser highlights [0.22..0.55]
    bw = np.full((h, w), 0.76, dtype=np.float32)
    bw[:72, :] = np.linspace(0.22, 0.52, 72, dtype=np.float32)[:, None]
    bw = np.clip(bw + rng.normal(0.0, 0.02, size=(h, w)).astype(np.float32), 0.18, 0.90)
    bw_u16 = (np.stack([bw, bw, bw], axis=-1) * 65535.0).astype(np.uint16)

    state = detect_image_state(bw_u16, FrameGeometry())
    assert state.is_bw is True
    assert state.is_uninverted_neg is True
    assert UNINVERTED_NEGATIVE_REASON in state.review_reasons


def test_bw_mode_forces_neutral_even_with_auto_wb_and_saturation() -> None:
    arr = np.zeros((64, 64, 3), dtype=np.uint16)
    arr[..., 0] = 35000
    arr[..., 1] = 30000
    arr[..., 2] = 20000

    recipe = FrameRecipe(
        auto_levels=True, auto_wb=True, wb_strength=1.0, warmth=0.5, saturation=0.8
    )
    out = _render_via_pipeline(arr, FrameGeometry(), recipe, is_bw=True)
    assert out.dtype == np.uint16
    assert np.array_equal(out[..., 0], out[..., 1])
    assert np.array_equal(out[..., 1], out[..., 2])


def test_uint16_fullres_vs_proxy_render_mathematical_parity() -> None:
    # Create a smooth 2400x1600 uint16 image and its 1200x800 proxy
    h, w = 1600, 2400
    yy = np.linspace(0.08, 0.92, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.10, 0.88, w, dtype=np.float32)[None, :]
    r = np.clip(0.6 * xx + 0.3 * yy, 0.0, 1.0)
    g = np.clip(0.5 * yy + 0.25 * (1.0 - xx), 0.0, 1.0)
    b = np.clip(0.7 * (1.0 - yy) + 0.2 * xx, 0.0, 1.0)
    full_f32 = np.stack([r, g, b], axis=-1)
    full_u16 = np.round(full_f32 * 65535.0).astype(np.uint16)

    # Exact 2x downscale to 1200x800 proxy (like generate_previews)
    proxy_u16 = full_u16.reshape(800, 2, 1200, 2, 3).mean(axis=(1, 3)).astype(np.uint16)

    geom = FrameGeometry(
        crop_x=0.05, crop_y=0.05, crop_w=0.90, crop_h=0.90, rotation_deg=90
    )
    recipe = FrameRecipe(
        auto_levels=True,
        auto_wb=True,
        wb_strength=0.6,
        exposure_ev=0.25,
        contrast=0.35,
        warmth=0.15,
        tint=-0.05,
        saturation=0.2,
    )

    full_rendered_u16 = _render_via_pipeline(full_u16, geom, recipe)
    proxy_rendered_u16 = _render_via_pipeline(proxy_u16, geom, recipe)
    assert full_rendered_u16.dtype == np.uint16
    assert proxy_rendered_u16.dtype == np.uint16

    # Also verify exact float32 vs uint16 parity at identical resolution
    proxy_rendered_f32 = apply_recipe(
        (proxy_u16[40:760, 60:1140].astype(np.float32) / 65535.0),
        recipe,
    )
    proxy_rot_f32 = np.rot90(proxy_rendered_f32, k=-1)
    max_u16_f32_diff = float(
        np.max(
            np.abs((proxy_rendered_u16.astype(np.float32) / 65535.0) - proxy_rot_f32)
        )
    )
    assert max_u16_f32_diff < 1e-4

    # Downscale full-res rendered output 2x and compare against proxy rendered output
    # Note: 0.90 crop of (1600, 2400) rotated 90 deg has shape (2160, 1440, 3)
    full_down = (
        full_rendered_u16.reshape(1080, 2, 720, 2, 3).mean(axis=(1, 3)) / 65535.0
    )
    proxy_norm = proxy_rendered_u16.astype(np.float32) / 65535.0
    mean_diff = float(np.mean(np.abs(full_down - proxy_norm)))
    assert mean_diff == pytest.approx(0.0, abs=0.003)


def test_compute_before_after_produces_icc_managed_jpegs() -> None:
    adobe_icc = build_synthetic_adobe_rgb_icc()
    h, w = 160, 240
    img = np.zeros((h, w, 3), dtype=np.uint16)
    img[20:140, 20:220, 0] = np.linspace(8000, 40000, 200, dtype=np.uint16)[None, :]
    img[20:140, 20:220, 1] = 28000
    img[20:140, 20:220, 2] = 16000

    geom = FrameGeometry(crop_x=20 / w, crop_y=20 / h, crop_w=200 / w, crop_h=120 / h)
    recipe = FrameRecipe(auto_levels=True, exposure_ev=0.5, contrast=0.3)

    before_jpg, after_jpg = compute_before_after(
        img, geom, recipe, icc_bytes=adobe_icc, is_bw=False
    )
    assert len(before_jpg) > 500
    assert len(after_jpg) > 500
    assert before_jpg != after_jpg

    with (
        Image.open(io.BytesIO(before_jpg)) as pb,
        Image.open(io.BytesIO(after_jpg)) as pa,
    ):
        assert pb.format == "JPEG"
        assert pa.format == "JPEG"
        assert pb.size == (200, 120)
        assert pa.size == (200, 120)
        assert "icc_profile" in pb.info and len(pb.info["icc_profile"]) > 0
        assert "icc_profile" in pa.info and len(pa.info["icc_profile"]) > 0
