"""Tests for single-frame border crop, deskew, dark-frame protection, and multi-frame splitting."""

from __future__ import annotations

import cv2
import numpy as np

from scansieve.imaging.geometry import (
    AMBIGUOUS_SKEW_REASON,
    LOW_CROP_CONFIDENCE_REASON,
    FrameGeometry,
    detect_multiframe_layout,
    detect_single_frame_crop,
)
from scansieve.imaging.pipeline import FrameRecipe
from tests.test_detect_and_pipeline import _render_via_pipeline


def _make_textured_scene(h: int, w: int, seed: int = 42) -> np.ndarray:
    """Create a rich, realistic uint16 synthetic scene (gradient + texture + color variation)."""
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.25, 0.85, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.20, 0.80, w, dtype=np.float32)[None, :]
    r = np.clip(0.55 * yy + 0.30 * xx + 0.08 * np.sin(xx * 20.0), 0.10, 0.92)
    g = np.clip(0.45 * xx + 0.25 * (1.0 - yy) + 0.12 * np.cos(yy * 18.0), 0.12, 0.90)
    b = np.clip(0.65 * (1.0 - xx) + 0.20 * yy, 0.10, 0.88)
    noise = rng.normal(0.0, 0.03, size=(h, w, 3)).astype(np.float32)
    rgb = np.clip(np.stack([r, g, b], axis=-1) + noise, 0.05, 0.95)
    return (rgb * 65535.0).astype(np.uint16)


def test_single_frame_dark_rebate_crop_and_inset() -> None:
    h, w = 600, 900
    canvas = np.full((h, w, 3), 1200, dtype=np.uint16)  # ~0.018 dark rebate
    bx, by = 45, 30  # 5% left/right, 5% top/bottom
    scene = _make_textured_scene(h - 2 * by, w - 2 * bx)
    canvas[by : h - by, bx : w - bx] = scene

    geom = detect_single_frame_crop(canvas)
    assert geom.needs_review is False
    assert geom.crop_confidence >= 0.75
    assert LOW_CROP_CONFIDENCE_REASON not in geom.review_reasons

    # Must crop slightly past 5% border due to 1.2% safety inset, leaving zero border pixels
    assert 0.055 <= geom.crop_x <= 0.08
    assert 0.055 <= geom.crop_y <= 0.08
    assert 0.84 <= geom.crop_w <= 0.89
    assert 0.84 <= geom.crop_h <= 0.89

    rendered = _render_via_pipeline(canvas, geom, FrameRecipe(auto_levels=False))
    assert rendered.dtype == np.uint16
    assert rendered.min() > 3000  # No dark rebate pixels survived


def test_single_frame_white_scanner_border_crop() -> None:
    h, w = 600, 900
    canvas = np.full((h, w, 3), 63500, dtype=np.uint16)  # ~0.97 white scanner border
    bx, by = 54, 36  # 6% border
    canvas[by : h - by, bx : w - bx] = _make_textured_scene(
        h - 2 * by, w - 2 * bx, seed=7
    )

    geom = detect_single_frame_crop(canvas)
    assert geom.needs_review is False
    assert geom.crop_confidence >= 0.75
    assert 0.065 <= geom.crop_x <= 0.09
    assert 0.065 <= geom.crop_y <= 0.09
    assert 0.82 <= geom.crop_w <= 0.87
    assert 0.82 <= geom.crop_h <= 0.87


def test_tilted_frame_deskew_detection_and_straightening() -> None:
    h, w = 600, 900
    canvas = np.full((h, w, 3), 1000, dtype=np.uint16)
    inner = _make_textured_scene(540, 820, seed=11)
    canvas[30:570, 40:860] = inner

    # Tilt the scan by -2.5 degrees inside the dark border
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -2.5, 1.0)
    tilted = cv2.warpAffine(
        canvas,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(1000, 1000, 1000),
    )

    geom = detect_single_frame_crop(tilted)
    assert -5.0 <= geom.deskew_deg <= 5.0
    assert abs(geom.deskew_deg - 2.5) < 0.7

    rendered = _render_via_pipeline(tilted, geom, FrameRecipe(auto_levels=False))
    # Verify border-safe deskew left no black corner triangles inside the cropped frame
    corners = [
        rendered[0, 0].mean(),
        rendered[0, -1].mean(),
        rendered[-1, 0].mean(),
        rendered[-1, -1].mean(),
    ]
    assert min(corners) > 3000


def test_dark_night_shot_overcrop_protection() -> None:
    h, w = 600, 900
    # Night shot: very dark sky across top 40% and left 25%, lit street/windows in bottom-right
    rng = np.random.default_rng(99)
    night = np.full((h, w, 3), 1500, dtype=np.uint16)
    night[int(h * 0.42) :, int(w * 0.28) :] = _make_textured_scene(
        h - int(h * 0.42), w - int(w * 0.28), seed=99
    )
    # Add sparse pinpoint stars in the night sky
    for _ in range(25):
        sy = int(rng.integers(10, int(h * 0.38)))
        sx = int(rng.integers(10, w - 10))
        night[sy : sy + 2, sx : sx + 2] = 52000

    geom = detect_single_frame_crop(night)
    assert geom.crop_w >= 0.82
    assert geom.crop_h >= 0.82
    assert geom.crop_confidence < 0.6
    assert geom.needs_review is True
    assert LOW_CROP_CONFIDENCE_REASON in geom.review_reasons


def test_multiframe_4_frame_flatbed_strip_split() -> None:
    # Synthetic Epson-style 4-frame 35mm strip (2000 x 360) with dark film holder gutters
    h, w = 360, 2000
    strip = np.full((h, w, 3), 900, dtype=np.uint16)
    frame_w = 420
    frame_h = 280
    y0 = 40
    xs = [55, 535, 1015, 1495]
    for idx, x0 in enumerate(xs):
        strip[y0 : y0 + frame_h, x0 : x0 + frame_w] = _make_textured_scene(
            frame_h, frame_w, seed=10 + idx
        )

    res = detect_multiframe_layout(strip)
    assert res.is_multiframe is True
    assert len(res.frames) == 4
    assert [f.frame_index for f in res.frames] == [0, 1, 2, 3]
    # Ordered left-to-right
    centers_x = [f.crop_x + f.crop_w * 0.5 for f in res.frames]
    assert centers_x == sorted(centers_x)
    # Each frame has clean inner crop excluding dark gutters
    for f in res.frames:
        assert 0.16 <= f.crop_w <= 0.22
        assert 0.65 <= f.crop_h <= 0.82
        rendered = _render_via_pipeline(strip, f, FrameRecipe(auto_levels=False))
        assert rendered.min() > 2500


def test_multiframe_2x2_grid_reading_order() -> None:
    h, w = 800, 1200
    sheet = np.full((h, w, 3), 1000, dtype=np.uint16)
    positions = [(60, 50), (640, 50), (60, 430), (640, 430)]  # TL, TR, BL, BR
    for idx, (x0, y0) in enumerate(positions):
        sheet[y0 : y0 + 320, x0 : x0 + 500] = _make_textured_scene(
            320, 500, seed=50 + idx
        )

    res = detect_multiframe_layout(sheet)
    assert res.is_multiframe is True
    assert len(res.frames) == 4
    # Verify reading order: top row L->R, then bottom row L->R
    f0, f1, f2, f3 = res.frames
    assert f0.crop_y < f2.crop_y and f1.crop_y < f3.crop_y
    assert f0.crop_x < f1.crop_x
    assert f2.crop_x < f3.crop_x


def test_single_frame_coolscan_with_dark_center_shadow_never_falsely_split() -> None:
    # 3:2 single frame with thin border and a dark vertical shadow/tree down the middle
    h, w = 600, 900
    canvas = np.full((h, w, 3), 1100, dtype=np.uint16)
    scene = _make_textured_scene(540, 840, seed=33)
    # Dark vertical tree trunk (~7% wide) inside the scene
    scene[:, 390:450] = 2200
    canvas[30:570, 30:870] = scene

    res = detect_multiframe_layout(canvas)
    assert res.is_multiframe is False
    assert len(res.frames) == 1


def test_uninverted_negative_dark_sky_not_overcropped() -> None:
    """Healthy dense sky in an uninverted negative (dark raw top region) must not be cropped off."""
    h, w = 600, 900
    rng = np.random.default_rng(77)
    frame = _make_textured_scene(h, w, seed=77).astype(np.float32) / 65535.0
    # Dense negative sky across top 16% (smooth dark gradient ~0.03..0.06 with film grain)
    yy = np.linspace(0.032, 0.065, int(h * 0.16), dtype=np.float32)[:, None, None]
    sky = np.clip(
        yy + rng.normal(0.0, 0.012, size=(int(h * 0.16), w, 3)).astype(np.float32),
        0.01,
        0.12,
    )
    frame[: int(h * 0.16), :, :] = sky
    raw_u16 = (np.clip(frame, 0.0, 1.0) * 65535.0).astype(np.uint16)

    geom = detect_single_frame_crop(raw_u16)
    assert geom.crop_y <= 0.02
    assert geom.crop_h >= 0.96


def test_dark_frame_bright_scanner_lip_sliver_cropped() -> None:
    """Thin bright scanner-lip hairline immediately inside a dark holder border must be trimmed cleanly."""
    h, w = 600, 900
    canvas = np.full((h, w, 3), 1000, dtype=np.uint16)  # ~0.015 dark holder rebate
    # Inner dark/shadow scene (~0.10..0.18 luminance)
    inner = np.clip(
        _make_textured_scene(570, 860, seed=55).astype(np.float32) * 0.22, 5000, 22000
    ).astype(np.uint16)
    canvas[15:585, 20:880] = inner
    # 3-px bright scanner-lip diffraction hairline right on left edge (x=20..22)
    canvas[15:585, 20:23] = 52000

    geom = detect_single_frame_crop(canvas)
    rendered = _render_via_pipeline(canvas, geom, FrameRecipe(auto_levels=False))
    # Bright 52000 sliver on left edge must be completely removed
    assert rendered[:, 0].max() < 26000
    assert rendered.min() > 3500


def test_force_split_produces_multiple_frames() -> None:
    h, w = 400, 900
    canvas = _make_textured_scene(h, w, seed=77)
    res = detect_multiframe_layout(canvas, force_split=True)
    assert res.is_multiframe is True
    assert len(res.frames) >= 2
    assert isinstance(res.frames[0], FrameGeometry)


def test_tilted_white_paper_edge_over_gray_flatbed_strip_cropped_and_deskewed() -> None:
    """Flatbed scan with dark photo, medium-gray bottom strip, and tilted white paper edge."""
    h, w = 520, 760
    rng = np.random.default_rng(101)
    # Dark interior scene with mid-tone subject in the center
    canvas = rng.integers(3200, 7500, size=(h, w, 3), dtype=np.uint16)
    canvas[80:430, 220:540, :] = rng.integers(
        18000, 38000, size=(350, 320, 3), dtype=np.uint16
    )

    # Medium-gray flatbed strip along the bottom (rows 488..520)
    canvas[488:, :, :] = 29000
    # Slightly tilted (~0.6 deg) bright white paper edge above the gray strip:
    # thicker on the left (rows 474..488), tapering down toward the right (rows 482..488)
    for x in range(w):
        y_top = int(round(474 + (x / float(w)) * 8.0))
        canvas[y_top:488, x, :] = 62000

    geom = detect_single_frame_crop(canvas)
    assert abs(geom.deskew_deg) >= 0.25

    from scansieve.imaging.pipeline import apply_geometry_f32

    cropped_f32 = apply_geometry_f32(canvas.astype(np.float32) / 65535.0, geom)
    # Bottom row of the cropped result must not contain the bright white paper sliver
    assert float(np.percentile(cropped_f32[-1, :, :], 90)) < 0.70


def test_straight_border_with_angled_interior_slats_not_twisted() -> None:
    """Straight film border with angled interior fence/wall slats (~3 deg) must stay at 0.0 deg."""
    h, w = 600, 900
    canvas = _make_textured_scene(h, w, seed=123)
    # Straight black film rebate on the left only (like a Coolscan edge), ~4.5% wide
    canvas[:, :40, :] = 900
    # Draw strong vertical-ish corrugated fence slats tilted by ~3 deg inside the photo (x=70..220)
    for base_x in range(75, 210, 22):
        for y in range(20, h - 20):
            sx = int(round(base_x + (y / float(h)) * 28.0))
            if 45 <= sx < w - 2:
                canvas[y, sx : sx + 2, :] = 60000

    geom = detect_single_frame_crop(canvas)
    assert abs(geom.deskew_deg) < 0.15


def test_conflicting_border_tilt_flags_ambiguous_skew() -> None:
    """Conflicting tilt lines on opposite detected borders stay at 0 deg and flag ambiguous_skew."""
    from scansieve.imaging.geometry import _estimate_edge_line_deskew_deg

    h, w = 520, 760
    lum = np.full((h, w), 0.15, dtype=np.float32)
    # Top detected border slopes +1.8 deg (down-right)
    for x in range(w):
        yt = int(round(14 + (x / float(w)) * 24.0))
        lum[max(0, yt - 2) : min(h, yt + 2), x] = 0.92
    # Bottom detected border slopes -1.8 deg (up-right)
    for x in range(w):
        yb = int(round((h - 14) - (x / float(w)) * 24.0))
        lum[max(0, yb - 2) : min(h, yb + 2), x] = 0.92

    angle, ambiguous = _estimate_edge_line_deskew_deg(
        lum,
        border_box=(0, 24, w, h - 24),
        detected_edges=(False, True, False, True),
        max_deskew_deg=5.0,
    )
    assert angle == 0.0
    assert ambiguous is True
    assert AMBIGUOUS_SKEW_REASON == "ambiguous_skew"


def test_force_split_halves_handles_tiny_images() -> None:
    """AUD-044: _force_split_halves must not crash with empty argmin slice on <4px images."""
    from scansieve.imaging.geometry import _force_split_halves

    tiny = np.full((3, 3, 3), 0.5, dtype=np.float32)
    frames = _force_split_halves(tiny, inset_pct=0.013, max_deskew_deg=5.0)
    assert len(frames) == 2
    assert all(0.0 <= f.crop_x < 1.0 and f.crop_w > 0.0 for f in frames)
