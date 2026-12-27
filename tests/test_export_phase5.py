"""Phase 5 integration tests: 16-bit archival export, ICC/EXIF provenance, routing, and retry."""

from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms, features
from typer.testing import CliRunner

from scansieve.cli import app
from scansieve.config import get_app_paths
from scansieve.db.repository import CatalogRepository
from scansieve.db.scanner import scan_root
from scansieve.export.metadata import (
    FrameExportMetadata,
    apply_exiftool_metadata,
    build_software_string,
    build_xmp_packet,
    format_exif_datetime,
)
from scansieve.export.profile import ExportProfile
from scansieve.export.runner import retry_export_run, run_export
from scansieve.imaging.analyze import analyze_catalog_geometry
from scansieve.imaging.geometry import FrameGeometry
from scansieve.imaging.pipeline import FrameRecipe
from tests.test_detect_and_pipeline import _render_via_pipeline
from tests.test_geometry import _make_textured_scene
from tests.test_loader import build_synthetic_adobe_rgb_icc, write_nikon_subifd_nef
from tests.test_web_server import _http_json, _wait_for_jobs_idle, running_server


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_bordered_u16(w: int = 360, h: int = 240, *, seed: int = 11) -> np.ndarray:
    scene = _make_textured_scene(h - 32, w - 32, seed=seed)
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    canvas[16 : h - 16, 16 : w - 16] = scene
    return np.clip(np.round(canvas * 65535.0), 0, 65535).astype(np.uint16)


def test_export_16bit_zstd_icc_and_viewing_exif(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCANSIEVE_EXPORT_INPROCESS", "1")
    src_root = tmp_path / "scans"
    (src_root / "Roll01").mkdir(parents=True)
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "exports"

    icc_bytes = build_synthetic_adobe_rgb_icc("Nikon Adobe RGB 4.0.0.3000")
    nef_path = src_root / "Roll01" / "coolscan_001.nef"
    full_u16 = _make_bordered_u16(360, 240, seed=42)
    write_nikon_subifd_nef(nef_path, full_u16, icc_bytes)
    orig_sha = _sha256_file(nef_path)

    paths = get_app_paths(data_dir)
    scan_root(src_root, paths=paths, workers=1)
    analyze_catalog_geometry(paths=paths, workers=1)

    repo = CatalogRepository(paths.db_path)
    frames, total = repo.list_frames()
    assert total == 1
    frame_id = int(frames[0]["id"])

    # Use identity-like recipe on geometry_only_master to verify exact pixel identity under ZSTD
    recipe = FrameRecipe(
        auto_levels=False, exposure_ev=0.0, contrast=0.0, saturation=0.0
    )
    repo.update_frame(
        frame_id,
        {
            "status": "approved",
            "date_iso": "1998-07-14",
            "date_source": "manual",
            "rotation_deg": 90,
            "recipe_json": recipe.model_dump_json(),
        },
    )

    profile = ExportProfile(
        scope="approved",
        export_masters=True,
        master_mode="geometry_only_master",
        master_compression="zstd",
        export_viewing=True,
        viewing_format="jpeg",
        viewing_quality=92,
    )
    summary = run_export(out_dir, profile, paths=paths, workers=1, use_exiftool=False)
    assert summary.status == "completed"
    assert summary.completed_items == 1
    assert summary.failed_items == 0

    master_tif = out_dir / "Roll01" / "coolscan_001.tif"
    viewing_jpg = out_dir / "Roll01" / "coolscan_001.jpg"
    assert master_tif.is_file()
    assert viewing_jpg.is_file()

    # (a) 16-bit uint16 preservation + embedded ICC byte equality + DPI + TIFF provenance
    with tifffile.TiffFile(master_tif) as tif:
        page = tif.pages[0]
        assert page.compression == tifffile.COMPRESSION.ZSTD
        assert page.bitspersample == 16
        assert page.samplesperpixel == 3
        assert page.tags["InterColorProfile"].value == icc_bytes
        assert page.tags["Make"].value == "Nikon"
        assert page.tags["Model"].value == "Nikon SUPER COOLSCAN 5000 ED"
        assert page.tags["Software"].value == build_software_string(
            "Nikon Scan 4.0.3 W"
        )
        assert page.tags["XResolution"].value == (4000, 1)
        exif_ifd = page.tags["ExifTag"].value
        assert exif_ifd["DateTimeOriginal"] == "1998:07:14 12:00:00"
        assert exif_ifd["DateTimeDigitized"] == "2015:08:05 19:40:44"
        decoded_master = page.asarray()

    assert decoded_master.dtype == np.uint16

    # (b) ZSTD compression achieves exact lossless pixel identity against the shared pipeline
    detail = repo.get_frame_detail(frame_id)
    assert detail is not None
    geom = FrameGeometry(
        frame_index=0,
        crop_x=detail["crop_x"],
        crop_y=detail["crop_y"],
        crop_w=detail["crop_w"],
        crop_h=detail["crop_h"],
        deskew_deg=detail["deskew_deg"],
        rotation_deg=detail["rotation_deg"],
    )
    expected_u16 = _render_via_pipeline(full_u16, geom, recipe, is_bw=False)
    assert np.array_equal(decoded_master, expected_u16)

    # (c) Viewing JPEG is 8-bit sRGB with valid DateTimeOriginal EXIF tag
    with Image.open(viewing_jpg) as im:
        assert im.mode == "RGB"
        assert im.size == (decoded_master.shape[1], decoded_master.shape[0])
        view_icc = im.info.get("icc_profile")
        assert view_icc is not None
        desc = ImageCms.getProfileDescription(
            ImageCms.ImageCmsProfile(io.BytesIO(view_icc))
        )
        assert "srgb" in desc.lower()
        exif = im.getexif()
        assert exif[271] == "Nikon"
        assert "ScanSieve" in exif[305]
        sub_exif = exif.get_ifd(0x8769)
        assert sub_exif[36867] == "1998:07:14 12:00:00"
        assert sub_exif[36868] == "2015:08:05 19:40:44"

    # Strict read-only source invariant
    assert _sha256_file(nef_path) == orig_sha


def test_folder_routing_multiframe_undated_and_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCANSIEVE_EXPORT_INPROCESS", "1")
    src_root = tmp_path / "scans"
    (src_root / "RollA").mkdir(parents=True)
    (src_root / "RollB").mkdir(parents=True)
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "exports"

    img_u16 = _make_bordered_u16(240, 180, seed=7)
    tifffile.imwrite(
        src_root / "RollA" / "frame.tif", img_u16, photometric="rgb", metadata=None
    )
    tifffile.imwrite(
        src_root / "RollB" / "frame.tif", img_u16, photometric="rgb", metadata=None
    )
    tifffile.imwrite(
        src_root / "RollB" / "undated.tif", img_u16, photometric="rgb", metadata=None
    )

    paths = get_app_paths(data_dir)
    scan_root(src_root, paths=paths, workers=1)
    repo = CatalogRepository(paths.db_path)

    # Add a second virtual frame onto RollB/undated.tif so it becomes multiframe (dated)
    frames, _ = repo.list_frames()
    by_rel = {f["rel_path"]: f for f in frames}
    undated_id = int(by_rel["RollB/undated.tif"]["id"])
    # Make RollA/frame.tif and RollB/frame.tif both dated 2001-05-06 -> collision test!
    repo.update_frame(
        int(by_rel["RollA/frame.tif"]["id"]),
        {"status": "approved", "date_iso": "2001-05-06"},
    )
    repo.update_frame(
        int(by_rel["RollB/frame.tif"]["id"]),
        {"status": "approved", "date_iso": "2001-05-06"},
    )
    # Make RollB/undated.tif stay undated and single-frame
    repo.update_frame(undated_id, {"status": "approved"})

    # Also test multiframe dated strip
    strip_path = src_root / "RollA" / "strip.tif"
    tifffile.imwrite(strip_path, img_u16, photometric="rgb", metadata=None)
    scan_root(src_root, paths=paths, workers=1)
    frames2, _ = repo.list_frames()
    strip_frame = next(f for f in frames2 if f["rel_path"] == "RollA/strip.tif")
    repo.update_frame(
        int(strip_frame["id"]), {"status": "approved", "date_iso": "2001-05-06"}
    )
    f2_detail = repo.add_virtual_frame(
        int(strip_frame["source_file_id"]),
        crop_x=0.5,
        crop_y=0.0,
        crop_w=0.5,
        crop_h=1.0,
    )
    repo.update_frame(
        int(f2_detail["id"]), {"status": "approved", "date_iso": "2001-05-06"}
    )

    profile = ExportProfile(
        scope="approved",
        folder_organization="by_date",
        export_masters=True,
        master_compression="adobe_deflate",
        export_viewing=True,
        viewing_format="webp",
        viewing_max_edge=160,
    )
    summary = run_export(out_dir, profile, paths=paths, workers=1, use_exiftool=False)
    assert summary.status == "completed"
    assert summary.total_items == 5

    # Dated single frames with collision -> frame.tif & frame_2.tif
    assert (out_dir / "2001" / "2001-05" / "frame.tif").is_file()
    assert (out_dir / "2001" / "2001-05" / "frame.webp").is_file()
    assert (out_dir / "2001" / "2001-05" / "frame_2.tif").is_file()
    assert (out_dir / "2001" / "2001-05" / "frame_2.webp").is_file()

    # Multi-frame dated -> _f01 and _f02
    assert (out_dir / "2001" / "2001-05" / "strip_f01.tif").is_file()
    assert (out_dir / "2001" / "2001-05" / "strip_f02.tif").is_file()

    # Undated routing -> Undated/{rel_dir}/{stem}
    assert (out_dir / "Undated" / "RollB" / "undated.tif").is_file()
    assert (out_dir / "Undated" / "RollB" / "undated.webp").is_file()

    # Check viewing max edge resize worked
    with Image.open(out_dir / "2001" / "2001-05" / "frame.webp") as im:
        assert max(im.size) <= 160


def test_resumable_export_retry_without_reexporting_done_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCANSIEVE_EXPORT_INPROCESS", "1")
    src_root = tmp_path / "scans"
    src_root.mkdir()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "exports"

    img_u16 = _make_bordered_u16(200, 150, seed=3)
    f1 = src_root / "ok_01.tif"
    f2 = src_root / "flaky_02.tif"
    tifffile.imwrite(f1, img_u16, photometric="rgb", metadata=None)
    tifffile.imwrite(f2, img_u16, photometric="rgb", metadata=None)

    paths = get_app_paths(data_dir)
    scan_root(src_root, paths=paths, workers=1)
    repo = CatalogRepository(paths.db_path)
    frames, _ = repo.list_frames()
    for fr in frames:
        repo.update_frame(
            int(fr["id"]), {"status": "approved", "date_iso": "1999-12-31"}
        )

    # Simulate f2 temporarily missing/unmounted during export
    hidden_f2 = tmp_path / "hidden_flaky_02.tif"
    f2.replace(hidden_f2)

    profile = ExportProfile(scope="approved", export_masters=True, export_viewing=True)
    partial_summary = run_export(
        out_dir, profile, paths=paths, workers=1, use_exiftool=False
    )
    assert partial_summary.status == "partial"
    assert partial_summary.completed_items == 1
    assert partial_summary.failed_items == 1

    ok_master = out_dir / "ok_01.tif"
    flaky_master = out_dir / "flaky_02.tif"
    assert ok_master.is_file()
    assert not flaky_master.exists()
    # Ensure no orphaned .tmp files remain
    assert not list(out_dir.glob("*.tmp*"))

    ok_mtime_before = ok_master.stat().st_mtime_ns
    time.sleep(0.05)

    # Restore f2 and retry via retry_export_run
    hidden_f2.replace(f2)
    retry_summary = retry_export_run(
        partial_summary.run_id, paths=paths, workers=1, use_exiftool=False
    )
    assert retry_summary.status == "completed"
    assert retry_summary.completed_items == 2
    assert retry_summary.failed_items == 0
    assert retry_summary.skipped_done == 1
    assert flaky_master.is_file()
    # Item 1 was NOT touched or re-exported
    assert ok_master.stat().st_mtime_ns == ok_mtime_before

    run_detail = repo.get_export_run(partial_summary.run_id, include_items=True)
    assert run_detail is not None
    by_rel = {it["rel_path"]: it for it in run_detail["items"]}
    assert by_rel["ok_01.tif"]["retry_count"] == 0
    assert by_rel["flaky_02.tif"]["retry_count"] == 1
    assert by_rel["flaky_02.tif"]["status"] == "done"


def test_cli_export_and_web_api_export_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCANSIEVE_EXPORT_INPROCESS", "1")
    src_root = tmp_path / "scans"
    src_root.mkdir()
    data_dir = tmp_path / "data"
    cli_out = tmp_path / "cli_out"
    web_out = tmp_path / "web_out"

    img_u16 = _make_bordered_u16(200, 150, seed=9)
    tifffile.imwrite(
        src_root / "roll_01.tif", img_u16, photometric="rgb", metadata=None
    )

    paths = get_app_paths(data_dir)
    scan_root(src_root, paths=paths, workers=1)
    repo = CatalogRepository(paths.db_path)
    frames, _ = repo.list_frames()
    repo.update_frame(
        int(frames[0]["id"]), {"status": "approved", "date_iso": "2004-08-09"}
    )

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "export",
            "--out",
            str(cli_out),
            "--scope",
            "approved",
            "--compression",
            "zstd",
            "--workers",
            "1",
            "--data-dir",
            str(data_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (cli_out / "roll_01.tif").is_file()
    assert (cli_out / "roll_01.jpg").is_file()

    # Verify HTTP API endpoints for export settings, preview, run, and retry
    with running_server(data_dir) as (_, port):
        st, settings_data = _http_json(port, "GET", "/api/export/settings")
        assert st == 200
        assert settings_data["profile"]["master_compression"] == "adobe_deflate"
        assert settings_data["profile"]["folder_organization"] == "preserve"

        st, prev = _http_json(
            port,
            "POST",
            "/api/export/preview",
            body={
                "destination_path": str(web_out),
                "profile": {
                    "scope": "approved",
                    "export_masters": True,
                    "export_viewing": True,
                },
            },
        )
        assert st == 200
        assert prev["total_frames"] == 1
        assert prev["samples"][0]["master_rel_path"] == "roll_01.tif"

        st, started = _http_json(
            port,
            "POST",
            "/api/exports",
            body={
                "destination_path": str(web_out),
                "profile": {
                    "scope": "approved",
                    "export_masters": True,
                    "export_viewing": True,
                },
                "workers": 1,
            },
        )
        assert st == 202
        run_id = started["run"]["id"]

        _wait_for_jobs_idle(port)
        st, run_detail = _http_json(port, "GET", f"/api/exports/{run_id}")
        assert st == 200
        assert run_detail["status"] == "completed"
        assert run_detail["completed_items"] == 1
        assert (web_out / "roll_01.tif").is_file()
        assert (web_out / "roll_01.jpg").is_file()


def test_metadata_helpers_and_exiftool_invocation(tmp_path: Path) -> None:
    assert format_exif_datetime("1998-07-14") == "1998:07:14 12:00:00"
    assert format_exif_datetime("2015-08-05T19:40:44") == "2015:08:05 19:40:44"
    assert format_exif_datetime("1998-07") is None
    assert "Nikon Scan 4.0.3 W; ScanSieve" in build_software_string(
        "Nikon Scan 4.0.3 W"
    )

    target = tmp_path / "sample.jpg"
    target.write_bytes(b"fake")
    meta = FrameExportMetadata(
        date_iso="1998-07-14",
        scan_datetime="2015-08-05T19:40:44",
        scanner_make="Nikon",
        scanner_model="Coolscan 5000",
        scanner_software="Nikon Scan 4.0.3 W",
        source_rel_path="Roll01/scan_01.nef",
        frame_index=0,
    )
    captured_lines: list[str] = []
    captured_argfile: list[Path] = []
    captured_kwargs: dict = {}

    def _capture_run(cmd, **kwargs):
        captured_kwargs.update(kwargs)
        assert cmd[0] == "exiftool"
        assert cmd[1] == "-@"
        af = Path(cmd[2])
        captured_argfile.append(af)
        captured_lines.extend(af.read_text(encoding="utf-8").splitlines())
        res = type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        return res

    with patch("scansieve.export.metadata.subprocess.run", side_effect=_capture_run):
        apply_exiftool_metadata(target, meta, "exiftool")
        assert captured_kwargs.get("encoding") == "utf-8"
        assert "-charset" in captured_lines
        assert "filename=utf8" in captured_lines
        assert "-EXIF:DateTimeOriginal=1998:07:14 12:00:00" in captured_lines
        assert "-XMP-photoshop:DateCreated=1998-07-14" in captured_lines
        assert "-EXIF:CreateDate=2015:08:05 19:40:44" in captured_lines
        assert "-XMP-xmp:CreateDate=2015-08-05T19:40:44" in captured_lines
        assert not any(a.startswith("-XMP:DateCreated=") for a in captured_lines)
        assert not any(
            a == "-XMP-photoshop:DateCreated=2015-08-05T19:40:44"
            for a in captured_lines
        )
        assert any(
            a.startswith("-Software=Nikon Scan 4.0.3 W; ScanSieve")
            for a in captured_lines
        )
        assert any(
            a.startswith(
                "-EXIF:UserComment=ScanSieve source=Roll01/scan_01.nef#frame=1"
            )
            for a in captured_lines
        )
        assert captured_lines[-2:] == ["--", str(target)]
        assert not captured_argfile[0].exists()


def test_partial_photo_date_and_scan_datetime_no_tag_collision(tmp_path: Path) -> None:
    target = tmp_path / "partial_date.tif"
    target.write_bytes(b"II*\x00")

    # Partial YYYY-MM photo date alongside full scan digitization timestamp
    meta_partial = FrameExportMetadata(
        date_iso="1998-07",
        scan_datetime="2015-08-05T19:40:44",
        scanner_make="Nikon",
        scanner_model="Coolscan 5000",
        scanner_software="Nikon Scan 4.0.3 W",
    )
    xmp_partial = build_xmp_packet(meta_partial).decode("utf-8")
    assert 'xmp:CreateDate="2015-08-05T19:40:44"' in xmp_partial
    assert 'photoshop:DateCreated="1998-07"' in xmp_partial
    assert 'scansieve:PhotoDate="1998-07"' in xmp_partial
    assert 'photoshop:DateCreated="2015-08-05T19:40:44"' not in xmp_partial

    captured_lines: list[str] = []

    def _capture_partial(cmd, **_kwargs):
        captured_lines.extend(Path(cmd[2]).read_text(encoding="utf-8").splitlines())
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    with patch(
        "scansieve.export.metadata.subprocess.run", side_effect=_capture_partial
    ):
        apply_exiftool_metadata(target, meta_partial, "exiftool")
        assert "-EXIF:DateTimeOriginal=1998:07" in captured_lines
        assert "-XMP-photoshop:DateCreated=1998-07" in captured_lines
        assert "-EXIF:CreateDate=2015:08:05 19:40:44" in captured_lines
        assert "-XMP-xmp:CreateDate=2015-08-05T19:40:44" in captured_lines
        assert (
            len(
                [
                    a
                    for a in captured_lines
                    if a.startswith("-XMP-photoshop:DateCreated=")
                ]
            )
            == 1
        )
        assert not any("DateCreated=2015-08-05" in a for a in captured_lines)

    # Undated photo (date_iso=None) with scan_datetime must NOT populate photoshop:DateCreated or DateTimeOriginal
    meta_undated = FrameExportMetadata(
        date_iso=None,
        scan_datetime="2015-08-05T19:40:44",
    )
    xmp_undated = build_xmp_packet(meta_undated).decode("utf-8")
    assert 'xmp:CreateDate="2015-08-05T19:40:44"' in xmp_undated
    assert "photoshop:DateCreated=" not in xmp_undated

    undated_lines: list[str] = []

    def _capture_undated(cmd, **_kwargs):
        undated_lines.extend(Path(cmd[2]).read_text(encoding="utf-8").splitlines())
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    with patch(
        "scansieve.export.metadata.subprocess.run", side_effect=_capture_undated
    ):
        apply_exiftool_metadata(target, meta_undated, "exiftool")
        assert "-EXIF:CreateDate=2015:08:05 19:40:44" in undated_lines
        assert "-XMP-xmp:CreateDate=2015-08-05T19:40:44" in undated_lines
        assert not any(a.startswith("-EXIF:DateTimeOriginal=") for a in undated_lines)
        assert not any("DateCreated=" in a for a in undated_lines)


def test_parallel_process_pool_export_and_avif(tmp_path: Path) -> None:
    """Verify real ProcessPoolExecutor pickling/execution on Windows/macOS/Linux."""
    src_root = tmp_path / "scans"
    src_root.mkdir()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "pool_out"

    for i in range(2):
        img_u16 = _make_bordered_u16(180, 140, seed=20 + i)
        tifffile.imwrite(
            src_root / f"shot_{i + 1}.tif", img_u16, photometric="rgb", metadata=None
        )

    paths = get_app_paths(data_dir)
    scan_root(src_root, paths=paths, workers=1)
    repo = CatalogRepository(paths.db_path)
    frames, _ = repo.list_frames()
    for fr in frames:
        repo.update_frame(
            int(fr["id"]), {"status": "approved", "date_iso": "2006-03-15"}
        )

    profile = ExportProfile(
        scope="approved",
        export_masters=True,
        master_compression="lzw",
        export_viewing=True,
        viewing_format="avif" if features.check("avif") else "jpeg",
    )
    summary = run_export(out_dir, profile, paths=paths, workers=2, use_exiftool=False)
    assert summary.status == "completed"
    assert summary.completed_items == 2
    assert (out_dir / "shot_1.tif").is_file()
    assert (out_dir / "shot_2.tif").is_file()


def test_preserve_folder_structure_and_date_subfolders_inside_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCANSIEVE_EXPORT_INPROCESS", "1")
    src_root = tmp_path / "scans"
    (src_root / "1998_Japan" / "Roll_01").mkdir(parents=True)
    (src_root / "1998_Japan" / "Roll_02").mkdir(parents=True)
    data_dir = tmp_path / "data"

    img_u16 = _make_bordered_u16(180, 140, seed=31)
    tifffile.imwrite(
        src_root / "1998_Japan" / "Roll_01" / "scan_01.tif",
        img_u16,
        photometric="rgb",
        metadata=None,
    )
    tifffile.imwrite(
        src_root / "1998_Japan" / "Roll_02" / "scan_02.tif",
        img_u16,
        photometric="rgb",
        metadata=None,
    )
    tifffile.imwrite(
        src_root / "1998_Japan" / "Roll_02" / "undated.tif",
        img_u16,
        photometric="rgb",
        metadata=None,
    )

    paths = get_app_paths(data_dir)
    scan_root(src_root, paths=paths, workers=1)
    repo = CatalogRepository(paths.db_path)
    frames, _ = repo.list_frames()
    by_rel = {f["rel_path"]: f for f in frames}
    repo.update_frame(
        int(by_rel["1998_Japan/Roll_01/scan_01.tif"]["id"]),
        {"status": "approved", "date_iso": "1998-07-12"},
    )
    repo.update_frame(
        int(by_rel["1998_Japan/Roll_02/scan_02.tif"]["id"]),
        {"status": "approved", "date_iso": "1998-08-03"},
    )
    repo.update_frame(
        int(by_rel["1998_Japan/Roll_02/undated.tif"]["id"]), {"status": "approved"}
    )

    # 1. Default mode: "preserve" mirrors nested folders cleanly
    out_preserve = tmp_path / "out_preserve"
    summary1 = run_export(
        out_preserve, ExportProfile(), paths=paths, workers=1, use_exiftool=False
    )
    assert summary1.status == "completed"
    assert (out_preserve / "1998_Japan" / "Roll_01" / "scan_01.tif").is_file()
    assert (out_preserve / "1998_Japan" / "Roll_01" / "scan_01.jpg").is_file()
    assert (out_preserve / "1998_Japan" / "Roll_02" / "scan_02.tif").is_file()
    assert (out_preserve / "1998_Japan" / "Roll_02" / "undated.tif").is_file()

    # 2. "preserve_by_date" creates date folders inside each input folder
    out_nested_date = tmp_path / "out_nested_date"
    summary2 = run_export(
        out_nested_date,
        ExportProfile(folder_organization="preserve_by_date"),
        paths=paths,
        workers=1,
        use_exiftool=False,
    )
    assert summary2.status == "completed"
    assert (
        out_nested_date / "1998_Japan" / "Roll_01" / "1998" / "1998-07" / "scan_01.tif"
    ).is_file()
    assert (
        out_nested_date / "1998_Japan" / "Roll_02" / "1998" / "1998-08" / "scan_02.jpg"
    ).is_file()
    assert (
        out_nested_date / "1998_Japan" / "Roll_02" / "Undated" / "undated.tif"
    ).is_file()


def test_selection_scope_exports_both_master_and_viewing_and_never_persists_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCANSIEVE_EXPORT_INPROCESS", "1")
    src_root = tmp_path / "scans"
    src_root.mkdir()
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "sel_out"

    img_u16 = _make_bordered_u16(180, 140, seed=42)
    tifffile.imwrite(src_root / "first.tif", img_u16, photometric="rgb", metadata=None)
    tifffile.imwrite(src_root / "second.tif", img_u16, photometric="rgb", metadata=None)

    paths = get_app_paths(data_dir)
    scan_root(src_root, paths=paths, workers=1)
    repo = CatalogRepository(paths.db_path)
    frames, _ = repo.list_frames()
    by_rel = {f["rel_path"]: f for f in frames}
    second_id = int(by_rel["second.tif"]["id"])

    with running_server(data_dir) as (_, port):
        st, started = _http_json(
            port,
            "POST",
            "/api/exports",
            body={
                "destination_path": str(out_dir),
                "frame_ids": [second_id],
                "profile": {
                    "scope": "selection",
                    "export_masters": True,
                    "export_viewing": True,
                },
                "workers": 1,
            },
        )
        assert st == 202
        _wait_for_jobs_idle(port)

        assert (out_dir / "second.tif").is_file()
        assert (out_dir / "second.jpg").is_file()
        assert not (out_dir / "first.tif").exists()
        assert not (out_dir / "first.jpg").exists()

        st, settings_data = _http_json(port, "GET", "/api/export/settings")
        assert st == 200
        assert settings_data["profile"]["scope"] == "approved"


def test_atomic_export_no_orphaned_tiff_when_viewing_copy_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_root = tmp_path / "scans"
    src_root.mkdir()
    out_dir = tmp_path / "atomic_out"

    img_u16 = _make_bordered_u16(160, 120, seed=19)
    src_path = src_root / "only.tif"
    tifffile.imwrite(src_path, img_u16, photometric="rgb", metadata=None)

    from scansieve.export.metadata import FrameExportMetadata
    from scansieve.export.writer import export_frame_files
    from scansieve.imaging.geometry import FrameGeometry
    from scansieve.imaging.pipeline import FrameRecipe

    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated viewing encode error")

    monkeypatch.setattr("scansieve.export.writer._stage_viewing_copy", _boom)

    master_dest = out_dir / "only.tif"
    viewing_dest = out_dir / "only.jpg"
    with pytest.raises(RuntimeError, match="simulated viewing encode error"):
        export_frame_files(
            source_path=src_path,
            frame_geom=FrameGeometry(),
            recipe=FrameRecipe(),
            is_bw=False,
            profile=ExportProfile(export_masters=True, export_viewing=True),
            meta=FrameExportMetadata(),
            master_dest=master_dest,
            viewing_dest=viewing_dest,
            use_exiftool=False,
        )

    assert not master_dest.exists()
    assert not viewing_dest.exists()
    assert not list(out_dir.glob("*.tmp*"))


def test_paired_export_rolls_back_master_when_second_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD-026: Failing the second Path.replace must rollback new master or restore pre-existing one."""
    from scansieve.export.metadata import FrameExportMetadata
    from scansieve.export.writer import export_frame_files
    from scansieve.imaging.geometry import FrameGeometry
    from scansieve.imaging.pipeline import FrameRecipe

    src_root = tmp_path / "scans"
    src_root.mkdir()
    src_path = src_root / "only.tif"
    tifffile.imwrite(
        src_path, _make_bordered_u16(120, 96, seed=21), photometric="rgb", metadata=None
    )

    # Case 1: overwrite=False with second replace raising -> zero orphans or placeholders
    out_new = tmp_path / "out_new"
    master_new = out_new / "only.tif"
    viewing_new = out_new / "only.jpg"
    orig_replace = Path.replace

    def _fail_viewing_replace(self: Path, target: Path | str) -> Path:
        if Path(target) == viewing_new:
            raise PermissionError("simulated lock on viewing copy")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", _fail_viewing_replace)
    with pytest.raises(PermissionError, match="simulated lock"):
        export_frame_files(
            source_path=src_path,
            frame_geom=FrameGeometry(),
            recipe=FrameRecipe(),
            is_bw=False,
            profile=ExportProfile(
                export_masters=True, export_viewing=True, overwrite=False
            ),
            meta=FrameExportMetadata(),
            master_dest=master_new,
            viewing_dest=viewing_new,
            use_exiftool=False,
        )
    assert not master_new.exists()
    assert not viewing_new.exists()
    assert not list(out_new.glob("*.tmp*"))

    # Case 2: overwrite=True with pre-existing master and obstructing viewing dir -> restore old master
    monkeypatch.setattr(Path, "replace", orig_replace)
    out_ov = tmp_path / "out_ov"
    master_ov = out_ov / "only.tif"
    viewing_ov = out_ov / "only.jpg"
    viewing_ov.mkdir(parents=True)
    master_ov.write_bytes(b"OLD_MASTER_BYTES")

    with pytest.raises((PermissionError, IsADirectoryError)):
        export_frame_files(
            source_path=src_path,
            frame_geom=FrameGeometry(),
            recipe=FrameRecipe(),
            is_bw=False,
            profile=ExportProfile(
                export_masters=True, export_viewing=True, overwrite=True
            ),
            meta=FrameExportMetadata(),
            master_dest=master_ov,
            viewing_dest=viewing_ov,
            use_exiftool=False,
        )
    assert master_ov.read_bytes() == b"OLD_MASTER_BYTES"
    assert not list(out_ov.glob("*.tmp*"))


def test_overwrite_false_concurrent_exports_produce_distinct_paths(
    tmp_path: Path,
) -> None:
    """AUD-026: Concurrent overwrite=False writers must not clobber each other."""
    from concurrent.futures import ThreadPoolExecutor

    from scansieve.export.metadata import FrameExportMetadata
    from scansieve.export.writer import export_frame_files
    from scansieve.imaging.geometry import FrameGeometry
    from scansieve.imaging.pipeline import FrameRecipe

    src_path = tmp_path / "only.tif"
    tifffile.imwrite(
        src_path, _make_bordered_u16(96, 80, seed=22), photometric="rgb", metadata=None
    )
    out_dir = tmp_path / "concurrent_out"

    def _run(_idx: int):
        return export_frame_files(
            source_path=src_path,
            frame_geom=FrameGeometry(),
            recipe=FrameRecipe(),
            is_bw=False,
            profile=ExportProfile(
                export_masters=True, export_viewing=True, overwrite=False
            ),
            meta=FrameExportMetadata(),
            master_dest=out_dir / "only.tif",
            viewing_dest=out_dir / "only.jpg",
            use_exiftool=False,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        r1, r2 = list(pool.map(_run, [0, 1]))
    assert r1.master_path is not None and r2.master_path is not None
    assert r1.master_path != r2.master_path
    assert r1.viewing_path is not None and r2.viewing_path is not None
    assert r1.viewing_path != r2.viewing_path
    assert r1.master_path.is_file() and r2.master_path.is_file()
    assert r1.viewing_path.is_file() and r2.viewing_path.is_file()
    assert not list(out_dir.glob("*.tmp*"))


def test_exiftool_argfile_blocks_newline_injection_and_xmp_strips_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD-027: Hostile newlines/controls must not inject ExifTool argfile lines or break XMP."""
    import subprocess
    import xml.etree.ElementTree as ET

    from scansieve.export.metadata import (
        FrameExportMetadata,
        apply_exiftool_metadata,
        build_xmp_packet,
    )

    hostile_meta = FrameExportMetadata(
        date_iso="1998-07-24\n-o\n/tmp/bad",
        scan_datetime="2020-01-01T12:00:00\r\n-execute",
        scanner_make="Nikon\n-o\n/tmp/evil.tif",
        scanner_model="LS-5000\x00\x07\x0b",
        scanner_software="VueScan\n-config\nevil.cfg",
        source_rel_path="roll\n01/scan\x01.tif",
        frame_index=0,
    )

    # XMP must remain well-formed XML 1.0
    xmp_bytes = build_xmp_packet(hostile_meta)
    ET.fromstring(xmp_bytes)

    captured: list[str] = []

    def _fake_run(cmd, **_kwargs):
        captured.append(Path(cmd[2]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr("scansieve.export.metadata.subprocess.run", _fake_run)
    apply_exiftool_metadata(tmp_path / "safe.tif", hostile_meta, "exiftool")
    lines = captured[0].splitlines()
    assert not any(ln.strip() in ("-o", "-execute", "-config") for ln in lines)
    assert lines[-2] == "--"
    assert lines[-1].endswith("safe.tif")
    for ln in lines:
        assert "\x00" not in ln and "\r" not in ln

    # Target filename with embedded newline must be rejected outright
    with pytest.raises(ValueError, match="Unsafe control"):
        apply_exiftool_metadata(
            tmp_path / "bad\nname.tif", FrameExportMetadata(), "exiftool"
        )


def test_exiftool_unicode_path_argfile_and_cleanup(tmp_path: Path) -> None:
    """AUD-013: Unicode paths use UTF-8 -@ argfile with -charset filename=utf8 and -- separator."""
    from scansieve.export.metadata import FrameExportMetadata, apply_exiftool_metadata

    target = tmp_path / "日本語_café.tif"
    target.write_bytes(b"II*\x00")
    meta = FrameExportMetadata(date_iso="1999-05-01")

    seen_argfile: list[Path] = []
    seen_lines: list[str] = []
    seen_encoding: list[str | None] = []

    def _fake_run(cmd, **kwargs):
        assert cmd[0] == "exiftool" and cmd[1] == "-@"
        af = Path(cmd[2])
        seen_argfile.append(af)
        seen_lines.extend(af.read_text(encoding="utf-8").splitlines())
        seen_encoding.append(kwargs.get("encoding"))
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    with patch("scansieve.export.metadata.subprocess.run", side_effect=_fake_run):
        apply_exiftool_metadata(target, meta, "exiftool")

    assert seen_encoding == ["utf-8"]
    assert "filename=utf8" in seen_lines
    assert seen_lines[-2:] == ["--", str(target)]
    assert not seen_argfile[0].exists()


def test_offline_roots_excluded_and_root_folder_filter_matches(tmp_path: Path) -> None:
    """AUD-012: Offline-only export fails upfront; mixed online+offline warns; root folder '.' matches root files."""
    online_root = tmp_path / "online_scans"
    offline_root = tmp_path / "offline_scans"
    (online_root / "sub").mkdir(parents=True)
    offline_root.mkdir(parents=True)

    tifffile.imwrite(
        online_root / "root_level.tif",
        _make_bordered_u16(120, 120, seed=1),
        photometric="rgb",
        metadata=None,
    )
    tifffile.imwrite(
        online_root / "sub" / "nested.tif",
        _make_bordered_u16(120, 120, seed=2),
        photometric="rgb",
        metadata=None,
    )
    tifffile.imwrite(
        offline_root / "off_frame.tif",
        _make_bordered_u16(120, 120, seed=3),
        photometric="rgb",
        metadata=None,
    )

    paths = get_app_paths(tmp_path / "data")
    s_on = scan_root(online_root, paths=paths, workers=1)
    s_off = scan_root(offline_root, paths=paths, workers=1)
    repo = CatalogRepository(paths.db_path)

    all_frames, _ = repo.list_frames(per_page=20)
    for fr in all_frames:
        repo.update_frame(fr["id"], {"status": "approved"})

    # Root-level folder filter "" / "." matches only root_level.tif (not sub/nested.tif)
    root_only_dot = repo.list_frames_for_export(
        scope="approved", root_id=s_on.root_id, folder="."
    )
    root_only_empty = repo.list_frames_for_export(
        scope="approved", root_id=s_on.root_id, folder=""
    )
    assert [r["rel_path"] for r in root_only_dot] == ["root_level.tif"]
    assert [r["rel_path"] for r in root_only_empty] == ["root_level.tif"]

    # Take offline_root offline
    repo.mark_root_online(s_off.root_id, is_online=False)

    # Targeting only the offline root fails upfront
    with pytest.raises(ValueError, match="offline"):
        run_export(
            tmp_path / "out_off_only",
            ExportProfile(scope="approved", export_masters=False, export_viewing=True),
            paths=paths,
            root_id=s_off.root_id,
            workers=1,
            use_exiftool=False,
        )

    # Mixed export exports online frames and reports skipped_offline_count == 1
    summary = run_export(
        tmp_path / "out_mixed",
        ExportProfile(scope="approved", export_masters=False, export_viewing=True),
        paths=paths,
        workers=1,
        use_exiftool=False,
    )
    assert summary.completed_items == 2
    assert summary.skipped_offline_count == 1
    assert summary.warning_message is not None


def test_export_sanitizes_windows_reserved_names_template_attr_and_overwrite_false(
    tmp_path: Path,
) -> None:
    """AUD-019: Sanitize CON/AUX/LPT1, catch {stem.foo} AttributeError, avoid overwrite=False collisions."""
    from scansieve.export.profile import (
        _sanitize_rel_segments,
        render_frame_stem_relpath,
    )

    assert _sanitize_rel_segments("CON/aux.tif/LPT1/ok") == [
        "_CON",
        "_aux.tif",
        "_LPT1",
        "ok",
    ]

    with pytest.raises(ValueError, match="Invalid export folder template"):
        render_frame_stem_relpath(
            rel_path="roll/frame.tif",
            frame_index=0,
            frame_count=1,
            is_multiframe=False,
            date_iso="1998-07-14",
            profile=ExportProfile(
                folder_organization="custom", dated_template="{stem.foo}"
            ),
        )

    # Two back-to-back queued exports with overwrite=False targeting same output folder
    src_root = tmp_path / "scans"
    src_root.mkdir()
    tifffile.imwrite(
        src_root / "dup.tif",
        _make_bordered_u16(120, 120, seed=7),
        photometric="rgb",
        metadata=None,
    )
    paths = get_app_paths(tmp_path / "data")
    scan_root(src_root, paths=paths, workers=1)
    repo = CatalogRepository(paths.db_path)
    items, _ = repo.list_frames()
    fid = items[0]["id"]
    repo.update_frame(fid, {"status": "approved"})

    out_dir = tmp_path / "out_no_overwrite"
    prof = ExportProfile(
        scope="approved", export_masters=True, export_viewing=True, overwrite=False
    )
    from scansieve.export.runner import create_export_run_with_stats, execute_export_run

    # Plan BOTH runs before executing either (simulates queued web exports)
    run1, _ = create_export_run_with_stats(
        repo=repo, destination_dir=out_dir, profile=prof
    )
    run2, _ = create_export_run_with_stats(
        repo=repo, destination_dir=out_dir, profile=prof
    )
    s1 = execute_export_run(run1, paths=paths, workers=1, use_exiftool=False)
    s2 = execute_export_run(run2, paths=paths, workers=1, use_exiftool=False)
    assert s1.completed_items == 1 and s2.completed_items == 1
    assert (out_dir / "dup.tif").is_file()
    assert (out_dir / "dup.jpg").is_file()
    assert (out_dir / "dup_2.tif").is_file()
    assert (out_dir / "dup_2.jpg").is_file()


def test_export_retry_exception_marks_both_job_and_run_failed(
    tmp_path: Path, monkeypatch
) -> None:
    """AUD-011: Failing submit_export_retry must mark both jobs and export_runs as failed."""
    from scansieve.export.runner import create_export_run_with_stats
    from scansieve.web.jobs import BackgroundJobRunner

    src_root = tmp_path / "scans"
    src_root.mkdir()
    tifffile.imwrite(
        src_root / "r.tif",
        _make_bordered_u16(120, 120, seed=9),
        photometric="rgb",
        metadata=None,
    )
    paths = get_app_paths(tmp_path / "data")
    scan_root(src_root, paths=paths, workers=1)
    repo = CatalogRepository(paths.db_path)
    items, _ = repo.list_frames()
    fid = items[0]["id"]
    repo.update_frame(fid, {"status": "approved"})

    run_id, _ = create_export_run_with_stats(
        repo=repo,
        destination_dir=tmp_path / "out_retry",
        profile=ExportProfile(
            scope="approved", export_masters=False, export_viewing=True
        ),
    )

    monkeypatch.setattr(
        "scansieve.web.jobs.execute_export_run",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("retry boom")),
    )
    runner = BackgroundJobRunner(paths, repo, no_ai=True)
    job_id = runner.submit_export_retry(run_id)
    runner.shutdown()

    job = repo.get_job(job_id)
    run = repo.get_export_run(run_id)
    assert job is not None and job["status"] == "failed"
    assert run is not None and run["status"] == "failed"


def test_export_reserved_spaces_casefold_templates_and_metadata_parity(
    tmp_path: Path,
) -> None:
    """AUD-043: CON .txt/nul .tif reserved-name check, case-fold collisions, template guard, partial-date/Unicode EXIF."""
    import tifffile
    from PIL import Image
    from scansieve.export.metadata import (
        FrameExportMetadata,
        append_tiff_exif_ifd,
        build_pillow_exif_bytes,
    )
    from scansieve.export.profile import _sanitize_rel_segments, plan_export_paths

    # 1. Trailing spaces/dots before extension still hit reserved-name guard
    assert _sanitize_rel_segments("CON .txt/nul .tif/LPT1  .jpg/ok") == [
        "_CON .txt",
        "_nul .tif",
        "_LPT1  .jpg",
        "ok",
    ]

    # 2. Case-insensitive collision planning across platforms
    prof = ExportProfile(scope="all", export_masters=True, export_viewing=False)
    planned = plan_export_paths(
        tmp_path / "out_case",
        prof,
        [
            {"id": 1, "rel_path": "Roll.tif", "frame_index": 0, "frame_count": 1},
            {"id": 2, "rel_path": "roll.tif", "frame_index": 0, "frame_count": 1},
        ],
    )
    assert planned[0].master_rel == "Roll.tif"
    assert planned[1].master_rel == "roll_2.tif"

    # 3. Preset + mismatched custom template raises ValueError instead of silently discarding
    with pytest.raises(ValueError, match="cannot be combined with preset"):
        ExportProfile(folder_organization="by_date", dated_template="{year}/{stem}")

    # 4. Partial ISO dates and Unicode UserComment survive pure-Python Pillow & TIFF fallbacks
    meta_year = FrameExportMetadata(
        date_iso="1998",
        source_rel_path="café/scan_01.tif",
        frame_index=0,
        record_source_provenance=True,
    )
    exif_bytes = build_pillow_exif_bytes(meta_year)
    parsed = Image.Exif()
    parsed.load(exif_bytes)
    ifd = parsed.get_ifd(0x8769)
    assert ifd[36867] == "1998"
    uc = ifd[37510]
    assert uc.startswith(b"UNICODE\x00")
    assert "café" in uc[8:].decode("utf-16-be")

    tif_path = tmp_path / "partial_unicode.tif"
    tifffile.imwrite(
        tif_path, _make_bordered_u16(32, 32, seed=4), photometric="rgb", metadata=None
    )
    meta_ym = FrameExportMetadata(
        date_iso="1998-07",
        source_rel_path="café/scan_02.tif",
        frame_index=1,
        record_source_provenance=True,
    )
    assert append_tiff_exif_ifd(tif_path, meta_ym) is True
    with tifffile.TiffFile(tif_path) as tf:
        exif_ifd = tf.pages[0].tags["ExifTag"].value
        assert exif_ifd["DateTimeOriginal"] == "1998:07"
        raw_uc = exif_ifd["UserComment"]
        decoded_uc = (
            raw_uc[8:].decode("utf-16-le")
            if isinstance(raw_uc, bytes) and raw_uc.startswith(b"UNICODE\x00")
            else str(raw_uc)
        )
        assert "café" in decoded_uc
