"""Tests for LittleCMS2 ICC conversion and preview/proxy asset generation."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from scansieve.imaging.color import generate_previews, load_proxy_image, to_srgb_uint8
from tests.test_loader import build_synthetic_adobe_rgb_icc


def test_to_srgb_uint8_applies_icc_transform() -> None:
    adobe_icc = build_synthetic_adobe_rgb_icc()
    # Saturated green in Adobe RGB converts to a measurably different sRGB triplet (brighter/shifted R&B).
    sample_u16 = np.full((32, 32, 3), 0, dtype=np.uint16)
    sample_u16[..., 0] = 16000
    sample_u16[..., 1] = 45000
    sample_u16[..., 2] = 12000

    unmanaged = np.asarray(to_srgb_uint8(sample_u16, icc_bytes=None))
    managed = np.asarray(to_srgb_uint8(sample_u16, icc_bytes=adobe_icc))

    assert unmanaged.dtype == np.uint8
    assert managed.dtype == np.uint8
    assert not np.array_equal(unmanaged, managed)


def test_generate_previews_creates_srgb_jpeg_and_16bit_proxy(tmp_path: Path) -> None:
    adobe_icc = build_synthetic_adobe_rgb_icc()
    src_u16 = np.zeros((1000, 2000, 3), dtype=np.uint16)
    src_u16[..., 0] = 42000
    src_u16[..., 1] = 28000
    src_u16[..., 2] = 14000

    preview_jpg = tmp_path / "previews" / "sample.jpg"
    proxy_tif = tmp_path / "previews" / "proxy" / "sample.tif"

    generate_previews(src_u16, adobe_icc, preview_jpg, proxy_tif)

    assert preview_jpg.is_file()
    assert proxy_tif.is_file()

    with Image.open(io.BytesIO(preview_jpg.read_bytes())) as pil_jpg:
        assert pil_jpg.format == "JPEG"
        assert pil_jpg.size == (1600, 800)
        assert "icc_profile" in pil_jpg.info
        assert len(pil_jpg.info["icc_profile"]) > 0

    proxy_arr = load_proxy_image(proxy_tif)
    assert proxy_arr.dtype == np.uint16
    assert proxy_arr.shape == (600, 1200, 3)
    assert int(proxy_arr[..., 0].mean()) > 40000


def test_to_srgb_uint8_warns_on_corrupt_icc(caplog) -> None:
    """AUD-044: Corrupt ICC profile fallback must log a warning instead of failing silently."""
    import logging

    sample = np.full((8, 8, 3), 0.5, dtype=np.float32)
    with caplog.at_level(logging.WARNING, logger="scansieve.imaging.color"):
        out = to_srgb_uint8(sample, icc_bytes=b"not-a-valid-icc-profile")
    assert out.mode == "RGB"
    assert any("ICC to sRGB conversion failed" in rec.message for rec in caplog.records)
