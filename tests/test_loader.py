"""Tests for the format-agnostic 16-bit NEF/TIFF loader and metadata inheritance."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
import tifffile

from scansieve.imaging.loader import (
    inspect_file,
    load_full_image,
    normalize_scanner_datetime,
)


def _s15fixed16(val: float) -> int:
    return int(round(val * 65536.0))


def _xyz_tag(x: float, y: float, z: float) -> bytes:
    return (
        b"XYZ "
        + b"\x00\x00\x00\x00"
        + struct.pack(">iii", _s15fixed16(x), _s15fixed16(y), _s15fixed16(z))
    )


def _desc_tag(description: str) -> bytes:
    ascii_bytes = description.encode("ascii") + b"\x00"
    # ICC v2 'desc' type: sig(4) + reserved(4) + ascii_len(4) + ascii + unicode_lang(4) + unicode_len(4) + script(2) + mac_len(1) + mac(67)
    return (
        b"desc"
        + b"\x00\x00\x00\x00"
        + struct.pack(">I", len(ascii_bytes))
        + ascii_bytes
        + struct.pack(">IIHB", 0, 0, 0, 0)
        + b"\x00" * 67
    )


def _text_tag(text: str) -> bytes:
    return b"text" + b"\x00\x00\x00\x00" + text.encode("ascii") + b"\x00"


def _curv_gamma_tag(gamma: float) -> bytes:
    # ICC 'curv' with count=1 encodes u8Fixed8Number gamma
    u8fixed8 = int(round(gamma * 256.0))
    return b"curv" + b"\x00\x00\x00\x00" + struct.pack(">IH", 1, u8fixed8)


def build_synthetic_adobe_rgb_icc(
    description: str = "Nikon Adobe RGB 4.0.0.3000",
) -> bytes:
    """Build a valid ICC v2 RGB display profile (Adobe RGB primaries, gamma 2.2) for testing."""
    # Adobe RGB (1998) primaries adapted to D50
    tag_payloads: list[tuple[bytes, bytes]] = [
        (b"desc", _desc_tag(description)),
        (b"cprt", _text_tag("Copyright 2026 ScanSieve Test")),
        (b"wtpt", _xyz_tag(0.9505, 1.0000, 1.0890)),
        (b"rXYZ", _xyz_tag(0.6097, 0.3111, 0.0195)),
        (b"gXYZ", _xyz_tag(0.2053, 0.6257, 0.0609)),
        (b"bXYZ", _xyz_tag(0.1492, 0.0632, 0.7446)),
        (b"rTRC", _curv_gamma_tag(2.2)),
        (b"gTRC", _curv_gamma_tag(2.2)),
        (b"bTRC", _curv_gamma_tag(2.2)),
    ]

    tag_count = len(tag_payloads)
    data_offset = 128 + 4 + 12 * tag_count
    table_entries = bytearray()
    body = bytearray()

    for sig, payload in tag_payloads:
        padded = payload + (b"\x00" * ((4 - len(payload) % 4) % 4))
        offset = data_offset + len(body)
        table_entries.extend(struct.pack(">4sII", sig, offset, len(payload)))
        body.extend(padded)

    total_size = data_offset + len(body)
    header = bytearray(128)
    struct.pack_into(
        ">I4sI4s4s4s",
        header,
        0,
        total_size,
        b"lcms",
        0x02400000,
        b"mntr",
        b"RGB ",
        b"XYZ ",
    )
    struct.pack_into(">HHHHHH", header, 24, 2026, 1, 1, 0, 0, 0)
    struct.pack_into(">4s4s", header, 36, b"acsp", b"APPL")
    struct.pack_into(
        ">Iiii",
        header,
        64,
        0,
        _s15fixed16(0.9642),
        _s15fixed16(1.0),
        _s15fixed16(0.8249),
    )

    return (
        bytes(header)
        + struct.pack(">I", tag_count)
        + bytes(table_entries)
        + bytes(body)
    )


def write_nikon_subifd_nef(path: Path, full_u16: np.ndarray, icc_bytes: bytes) -> None:
    """Write a synthetic Nikon Scan-style NEF (8-bit thumb + metadata on Page 0; 16-bit full-res in SubIFD)."""
    thumb_u8 = np.full((32, 48, 3), 128, dtype=np.uint8)
    with tifffile.TiffWriter(path) as tif:
        tif.write(
            thumb_u8,
            subifds=1,
            photometric="rgb",
            metadata=None,
            software="Nikon Scan 4.0.3 W",
            resolution=(4000, 4000),
            resolutionunit="INCH",
            extratags=[
                (34675, 7, len(icc_bytes), icc_bytes, True),
                (271, 2, None, "Nikon", True),
                (272, 2, None, "Nikon SUPER COOLSCAN 5000 ED", True),
                (306, 2, None, "2015.08.05 19.40.44", True),
            ],
        )
        tif.write(
            full_u16,
            subfiletype=0,
            photometric="rgb",
            metadata=None,
            software=False,
        )


def test_normalize_scanner_datetime() -> None:
    assert normalize_scanner_datetime("2015.08.05 19.40.44") == "2015-08-05T19:40:44"
    assert normalize_scanner_datetime("2020:11:02 08:15:30") == "2020-11-02T08:15:30"
    assert normalize_scanner_datetime("2020.11.02") == "2020-11-02"
    assert normalize_scanner_datetime("  \x00 ") is None


def test_nikon_subifd_selection_uint16_and_root_inheritance(tmp_path: Path) -> None:
    icc_bytes = build_synthetic_adobe_rgb_icc("Nikon Adobe RGB 4.0.0.3000")
    full_u16 = np.zeros((160, 240, 3), dtype=np.uint16)
    full_u16[:, :, 0] = 52000
    full_u16[:, :, 1] = 32768
    full_u16[:, :, 2] = 12345

    nef_path = tmp_path / "scan_001.NEF"
    write_nikon_subifd_nef(nef_path, full_u16, icc_bytes)

    meta = inspect_file(nef_path)
    assert meta.selected_ifd_label == "Page 0 -> SubIFD 0"
    assert (meta.width, meta.height) == (240, 160)
    assert meta.bit_depth == 16
    assert meta.channels == 3
    assert meta.has_ir_channel is False
    assert meta.icc_name == "Nikon Adobe RGB 4.0.0.3000"
    assert meta.icc_bytes == icc_bytes
    assert meta.scanner_make == "Nikon"
    assert meta.scanner_model == "Nikon SUPER COOLSCAN 5000 ED"
    assert meta.scanner_software == "Nikon Scan 4.0.3 W"
    assert meta.scan_datetime == "2015-08-05T19:40:44"
    assert meta.dpi_x == 4000.0
    assert meta.dpi_y == 4000.0

    arr, load_meta = load_full_image(nef_path)
    assert arr.dtype == np.uint16
    assert arr.shape == (160, 240, 3)
    assert np.array_equal(arr, full_u16)
    assert load_meta.icc_bytes == icc_bytes


def test_epson_single_page_tiff_and_cm_dpi_conversion(tmp_path: Path) -> None:
    img_u16 = np.linspace(0, 65535, 120 * 180 * 3, dtype=np.uint16).reshape(
        (120, 180, 3)
    )
    tiff_path = tmp_path / "epson_frame.tiff"
    tifffile.imwrite(
        tiff_path,
        img_u16,
        photometric="rgb",
        metadata=None,
        software="EPSON Scan",
        resolution=(1259.8425, 1259.8425),
        resolutionunit="CENTIMETER",
        extratags=[
            (271, 2, None, "EPSON", True),
            (272, 2, None, "Perfection V600", True),
            (306, 2, None, "2024:06:12 10:22:33", True),
        ],
    )

    arr, meta = load_full_image(tiff_path)
    assert meta.selected_ifd_label == "Page 0"
    assert (meta.width, meta.height) == (180, 120)
    assert meta.bit_depth == 16
    assert meta.channels == 3
    assert meta.has_ir_channel is False
    assert meta.scanner_make == "EPSON"
    assert meta.scanner_model == "Perfection V600"
    assert meta.scanner_software == "EPSON Scan"
    assert meta.scan_datetime == "2024-06-12T10:22:33"
    assert meta.dpi_x == pytest.approx(3200.0, rel=1e-3)
    assert arr.dtype == np.uint16
    assert np.array_equal(arr, img_u16)


def test_four_channel_rgbi_slices_rgb_and_flags_ir(tmp_path: Path) -> None:
    rgbi_u16 = np.zeros((90, 140, 4), dtype=np.uint16)
    rgbi_u16[..., 0] = 40000
    rgbi_u16[..., 1] = 25000
    rgbi_u16[..., 2] = 10000
    rgbi_u16[..., 3] = 60000  # IR dust/scratch channel

    rgbi_path = tmp_path / "coolscan_rgbi.tif"
    tifffile.imwrite(
        rgbi_path,
        rgbi_u16,
        photometric="rgb",
        extrasamples=["unspecified"],
        metadata=None,
    )

    arr, meta = load_full_image(rgbi_path)
    assert meta.channels == 4
    assert meta.has_ir_channel is True
    assert meta.bit_depth == 16
    assert arr.dtype == np.uint16
    assert arr.shape == (90, 140, 3)
    assert np.array_equal(arr, rgbi_u16[..., :3])


def test_separate_ir_page_detection_prefers_rgb_plane(tmp_path: Path) -> None:
    rgb_u16 = np.full((80, 100, 3), 30000, dtype=np.uint16)
    ir_u16 = np.full((80, 100), 50000, dtype=np.uint16)
    path = tmp_path / "split_ir.tif"
    with tifffile.TiffWriter(path) as tif:
        tif.write(rgb_u16, photometric="rgb", metadata=None)
        tif.write(
            ir_u16,
            photometric="minisblack",
            metadata=None,
            extratags=[(285, 2, None, "Infrared", True)],
        )

    arr, meta = load_full_image(path)
    assert meta.channels == 3
    assert meta.has_ir_channel is True
    assert arr.shape == (80, 100, 3)


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    bad = tmp_path / "image.jpg"
    bad.write_bytes(b"not a tiff")
    with pytest.raises(ValueError, match="Unsupported scan extension"):
        inspect_file(bad)


def test_loader_rejects_unsupported_formats_handles_bool_resunit_and_be_u16(
    tmp_path: Path,
) -> None:
    """AUD-044: Explicit errors for float/signed/CMYK/gray+alpha; bool->0/255; ResolutionUnit=1->None; >u2 ok."""
    # 1. Float32 TIFF rejected explicitly instead of silent truncation
    flt = tmp_path / "float32.tif"
    tifffile.imwrite(
        flt,
        np.full((16, 16, 3), 0.5, dtype=np.float32),
        photometric="rgb",
        metadata=None,
    )
    with pytest.raises(ValueError, match="floating-point"):
        load_full_image(flt)

    # 2. Signed int16 TIFF rejected explicitly
    s16 = tmp_path / "signed16.tif"
    tifffile.imwrite(
        s16, np.full((16, 16, 3), -10, dtype=np.int16), photometric="rgb", metadata=None
    )
    with pytest.raises(ValueError, match="signed integer"):
        load_full_image(s16)

    # 3. 2-channel gray+alpha rejected explicitly
    ga = tmp_path / "gray_alpha.tif"
    tifffile.imwrite(
        ga,
        np.full((16, 16, 2), 1200, dtype=np.uint16),
        photometric="minisblack",
        extrasamples=["unassalpha"],
        metadata=None,
    )
    with pytest.raises(ValueError, match="2-channel"):
        load_full_image(ga)

    # 4. CMYK rejected explicitly and not flagged as IR
    cmyk = tmp_path / "cmyk.tif"
    tifffile.imwrite(
        cmyk,
        np.full((16, 16, 4), 100, dtype=np.uint8),
        photometric="separated",
        metadata=None,
    )
    meta_cmyk = inspect_file(cmyk)
    assert meta_cmyk.has_ir_channel is False
    with pytest.raises(ValueError, match="CMYK"):
        load_full_image(cmyk)

    # 5. Bilevel bool expands to 0/255 uint8
    bilevel = tmp_path / "bilevel.tif"
    mask = np.zeros((8, 8), dtype=np.bool_)
    mask[0, 0] = True
    tifffile.imwrite(bilevel, mask, photometric="minisblack", metadata=None)
    arr_bi, _ = load_full_image(bilevel)
    assert arr_bi.dtype == np.uint8
    assert int(arr_bi[0, 0]) == 255
    assert int(arr_bi[1, 1]) == 0

    # 6. ResolutionUnit=1 (NONE) returns dpi_x/dpi_y = None
    no_unit = tmp_path / "res_none.tif"
    tifffile.imwrite(
        no_unit,
        np.full((16, 16, 3), 1000, dtype=np.uint16),
        photometric="rgb",
        resolution=(1, 1),
        resolutionunit="NONE",
        metadata=None,
    )
    meta_nu = inspect_file(no_unit)
    assert meta_nu.dpi_x is None
    assert meta_nu.dpi_y is None

    # 7. Big-endian uint16 TIFF loads cleanly in native byte order
    be = tmp_path / "be16.tif"
    be_arr = np.full((16, 16, 3), 40000, dtype=">u2")
    tifffile.imwrite(be, be_arr, byteorder=">", photometric="rgb", metadata=None)
    loaded_be, _ = load_full_image(be)
    assert loaded_be.dtype == np.uint16
    assert loaded_be.dtype.isnative
    assert int(loaded_be[0, 0, 0]) == 40000
