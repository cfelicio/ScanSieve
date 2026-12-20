"""End-to-end CLI and catalog integration tests for Phase 2 analyze-geometry and test-render."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from typer.testing import CliRunner

from scansieve.cli import app
from scansieve.config import get_app_paths
from scansieve.db.repository import CatalogRepository
from scansieve.imaging.geometry import LOW_CROP_CONFIDENCE_REASON
from scansieve.imaging.detect import UNINVERTED_NEGATIVE_REASON
from scansieve.imaging.pipeline import FrameRecipe
from tests.test_geometry import _make_textured_scene
from tests.test_loader import build_synthetic_adobe_rgb_icc, write_nikon_subifd_nef


def _write_stress_folder(scans_dir: Path) -> None:
    scans_dir.mkdir(parents=True, exist_ok=True)
    icc = build_synthetic_adobe_rgb_icc()

    # 1. Normal daylight frame with 5% dark border (Nikon SubIFD .NEF)
    daylight = np.full((600, 900, 3), 1000, dtype=np.uint16)
    daylight[30:570, 45:855] = _make_textured_scene(540, 810, seed=1)
    write_nikon_subifd_nef(scans_dir / "01_daylight.NEF", daylight, icc)

    # 2. Dark night frame (dark sky covering top 45% + left 30%)
    night = np.full((600, 900, 3), 1400, dtype=np.uint16)
    night[270:, 270:] = _make_textured_scene(330, 630, seed=2)
    tifffile.imwrite(scans_dir / "02_night.tif", night, photometric="rgb", metadata=None)

    # 3. B&W frame with white scanner border
    bw = np.full((600, 900, 3), 63500, dtype=np.uint16)
    grad = np.linspace(5000, 58000, 800, dtype=np.uint16)[None, :]
    gray_plane = np.repeat(grad, 520, axis=0)
    bw[40:560, 50:850] = np.stack([gray_plane, gray_plane, gray_plane], axis=-1)
    tifffile.imwrite(scans_dir / "03_bw.tif", bw, photometric="rgb", metadata=None)

    # 4. Uninverted orange-mask negative with dark border
    pos = np.full((520, 800, 3), 0.45, dtype=np.float32)
    pos[:160, :] = [0.04, 0.05, 0.05]
    pos[340:, :] = [0.85, 0.82, 0.78]
    orange_base = np.array([0.85, 0.48, 0.20], dtype=np.float32)
    neg_lin = orange_base[None, None, :] * np.power(10.0, -1.25 * np.power(pos, 2.2))
    neg_u16 = (np.clip(np.power(neg_lin, 1.0 / 2.2), 0.0, 1.0) * 65535.0).astype(np.uint16)
    neg_canvas = np.full((600, 900, 3), 1000, dtype=np.uint16)
    neg_canvas[40:560, 50:850] = neg_u16
    tifffile.imwrite(scans_dir / "04_uninverted_neg.tif", neg_canvas, photometric="rgb", metadata=None)

    # 5. 4-frame flatbed strip
    strip = np.full((360, 2000, 3), 900, dtype=np.uint16)
    for idx, x0 in enumerate([55, 535, 1015, 1495]):
        strip[40:320, x0 : x0 + 420] = _make_textured_scene(280, 420, seed=20 + idx)
    tifffile.imwrite(scans_dir / "05_flatbed_strip.tif", strip, photometric="rgb", metadata=None)


def test_cli_analyze_geometry_and_test_render_stress_folder(tmp_path: Path) -> None:
    runner = CliRunner()
    scans_dir = tmp_path / "stress_scans"
    _write_stress_folder(scans_dir)
    data_dir = tmp_path / "data"

    scan_res = runner.invoke(app, ["scan", str(scans_dir), "--workers", "2", "--data-dir", str(data_dir)])
    assert scan_res.exit_code == 0, scan_res.output
    assert "Ingested     : 5" in scan_res.stdout

    geom_res = runner.invoke(app, ["analyze-geometry", "--workers", "2", "--data-dir", str(data_dir)])
    assert geom_res.exit_code == 0, geom_res.output
    assert "Analyzed       : 5 (skipped: 0, errors: 0)" in geom_res.stdout
    assert "Multi-frame    : 1 sources -> 8 total frames" in geom_res.stdout

    # Second run without --recompute skips all 5 already-analyzed sources
    geom_res_2 = runner.invoke(app, ["analyze-geometry", "--workers", "1", "--data-dir", str(data_dir)])
    assert geom_res_2.exit_code == 0, geom_res_2.output
    assert "Analyzed       : 0 (skipped: 5, errors: 0)" in geom_res_2.stdout

    # Inspect catalog rows
    paths = get_app_paths(data_dir)
    repo = CatalogRepository(paths.db_path)
    with repo.connection() as conn:
        rows = conn.execute(
            """
            SELECT sf.rel_path, sf.is_multiframe, f.id AS frame_id, f.frame_index,
                   f.crop_x, f.crop_y, f.crop_w, f.crop_h, f.crop_confidence,
                   f.is_bw, f.is_uninverted_neg, f.recipe_json, f.needs_review, f.review_reasons_json
            FROM frames f
            JOIN source_files sf ON sf.id = f.source_file_id
            ORDER BY sf.rel_path ASC, f.frame_index ASC
            """
        ).fetchall()

    by_rel: dict[str, list] = {}
    for r in rows:
        by_rel.setdefault(str(r["rel_path"]), []).append(r)

    # Daylight frame: cleanly cropped, not needs_review, not bw
    day_row = by_rel["01_daylight.NEF"][0]
    assert day_row["is_multiframe"] == 0
    assert day_row["needs_review"] == 0
    assert day_row["is_bw"] == 0
    assert 0.05 <= day_row["crop_x"] <= 0.09

    # Night frame: protected against over-crop & flagged for review
    night_row = by_rel["02_night.tif"][0]
    assert night_row["crop_w"] >= 0.82 and night_row["crop_h"] >= 0.82
    assert night_row["crop_confidence"] < 0.6
    assert night_row["needs_review"] == 1
    assert LOW_CROP_CONFIDENCE_REASON in json.loads(night_row["review_reasons_json"])

    # B&W frame: detected cleanly
    bw_row = by_rel["03_bw.tif"][0]
    assert bw_row["is_bw"] == 1
    assert bw_row["is_uninverted_neg"] == 0

    # Uninverted negative: flagged & recipe initialized with invert_negative=True
    neg_row = by_rel["04_uninverted_neg.tif"][0]
    assert neg_row["is_uninverted_neg"] == 1
    assert neg_row["needs_review"] == 1
    assert UNINVERTED_NEGATIVE_REASON in json.loads(neg_row["review_reasons_json"])
    neg_recipe = FrameRecipe.from_json_str(neg_row["recipe_json"])
    assert neg_recipe.invert_negative is True

    # 4-frame strip: split into 4 ordered virtual frames
    strip_rows = by_rel["05_flatbed_strip.tif"]
    assert len(strip_rows) == 4
    assert all(r["is_multiframe"] == 1 for r in strip_rows)
    assert [r["frame_index"] for r in strip_rows] == [0, 1, 2, 3]

    # Run test-render on the uninverted negative frame & verify before.jpg / after.jpg
    out_dir = tmp_path / "render_out"
    render_res = runner.invoke(
        app,
        ["test-render", str(neg_row["frame_id"]), "--out-dir", str(out_dir), "--data-dir", str(data_dir)],
    )
    assert render_res.exit_code == 0, render_res.output
    before_path = out_dir / "before.jpg"
    after_path = out_dir / "after.jpg"
    assert before_path.is_file()
    assert after_path.is_file()

    with Image.open(before_path) as pb, Image.open(after_path) as pa:
        assert pb.size == pa.size
        before_arr = np.asarray(pb, dtype=np.float32)
        after_arr = np.asarray(pa, dtype=np.float32)
        # Before has orange mask (R >> B), after is inverted positive
        assert before_arr[..., 0].mean() > before_arr[..., 2].mean() + 30.0
        assert not np.array_equal(before_arr, after_arr)


def test_incremental_geometry_preserves_manual_virtual_frames_and_edits(tmp_path: Path) -> None:
    """AUD-003: Incremental analyze-geometry must not wipe manual virtual frames or crop edits."""
    import sqlite3
    from scansieve.config import get_app_paths
    from scansieve.db.repository import CatalogRepository
    from scansieve.db.scanner import scan_root
    from scansieve.db.schema import init_schema
    from scansieve.imaging.analyze import analyze_catalog_geometry

    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    data_dir = tmp_path / "data"
    paths = get_app_paths(data_dir)

    img_a = np.full((160, 200, 3), (42000, 31000, 22000), dtype=np.uint16)
    tifffile.imwrite(scans_dir / "file_a.tif", img_a, photometric="rgb", metadata=None)

    scan_root(scans_dir, paths=paths, workers=1)
    s1 = analyze_catalog_geometry(paths=paths, workers=1, recompute=False)
    assert s1.analyzed == 1

    repo = CatalogRepository(paths.db_path)
    frames_a, _ = repo.list_frames()
    assert len(frames_a) == 1
    src_a_id = frames_a[0]["source_file_id"]
    orig_frame_id = frames_a[0]["id"]

    # User edits crop on frame 0 and adds a manual virtual frame box
    repo.update_frame(orig_frame_id, {"crop_x": 0.11, "crop_y": 0.12, "crop_w": 0.44, "crop_h": 0.45})
    manual = repo.add_virtual_frame(src_a_id, crop_x=0.55, crop_y=0.55, crop_w=0.35, crop_h=0.35)
    assert isinstance(manual["recipe"], dict) and "auto_levels" in manual["recipe"]

    # Add a new file B, scan, and run incremental analyze-geometry (recompute=False)
    img_b = np.full((160, 200, 3), (25000, 42000, 30000), dtype=np.uint16)
    tifffile.imwrite(scans_dir / "file_b.tif", img_b, photometric="rgb", metadata=None)
    scan_root(scans_dir, paths=paths, workers=1)

    s2 = analyze_catalog_geometry(paths=paths, workers=1, recompute=False)
    assert s2.analyzed == 1  # Only file_b analyzed

    after_frames, _ = repo.list_frames(per_page=20)
    a_after = [f for f in after_frames if f["source_file_id"] == src_a_id]
    assert len(a_after) == 2
    assert abs(a_after[0]["crop_x"] - 0.11) < 1e-6
    assert abs(a_after[1]["crop_x"] - 0.55) < 1e-6

    # Migration backfill test: pre-geometry_analyzed_at DB should mark edited sources as analyzed
    mig_db = tmp_path / "mig.db"
    with sqlite3.connect(str(mig_db)) as conn:
        conn.executescript(
            """
            CREATE TABLE roots (id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL UNIQUE, label TEXT, is_online INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, last_scanned_at TEXT);
            CREATE TABLE source_files (id INTEGER PRIMARY KEY AUTOINCREMENT, root_id INTEGER NOT NULL, rel_path TEXT NOT NULL, abs_path_norm TEXT NOT NULL, file_size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, sha256_head TEXT NOT NULL, status TEXT NOT NULL, width INTEGER, height INTEGER, bit_depth INTEGER, channels INTEGER, has_ir_channel INTEGER NOT NULL DEFAULT 0, icc_name TEXT, icc_bytes BLOB, scanner_make TEXT, scanner_model TEXT, scanner_software TEXT, scan_datetime TEXT, dpi_x REAL, dpi_y REAL, is_multiframe INTEGER NOT NULL DEFAULT 0, preview_rel_path TEXT, proxy_rel_path TEXT, error_message TEXT, UNIQUE(root_id, rel_path));
            CREATE TABLE frames (id INTEGER PRIMARY KEY AUTOINCREMENT, source_file_id INTEGER NOT NULL, frame_index INTEGER NOT NULL DEFAULT 0, crop_x REAL NOT NULL DEFAULT 0.0, crop_y REAL NOT NULL DEFAULT 0.0, crop_w REAL NOT NULL DEFAULT 1.0, crop_h REAL NOT NULL DEFAULT 1.0, deskew_deg REAL NOT NULL DEFAULT 0.0, crop_confidence REAL NOT NULL DEFAULT 1.0, rotation_deg INTEGER NOT NULL DEFAULT 0, rotation_confidence REAL NOT NULL DEFAULT 1.0, is_bw INTEGER NOT NULL DEFAULT 0, is_uninverted_neg INTEGER NOT NULL DEFAULT 0, recipe_json TEXT NOT NULL DEFAULT '{}', date_raw_text TEXT, date_iso TEXT, date_source TEXT NOT NULL DEFAULT 'none', date_ambiguous INTEGER NOT NULL DEFAULT 0, date_confidence REAL NOT NULL DEFAULT 0.0, needs_review INTEGER NOT NULL DEFAULT 0, review_reasons_json TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'pending', vlm_notes TEXT, vlm_analyzed_at TEXT, updated_at TEXT NOT NULL, UNIQUE(source_file_id, frame_index));
            INSERT INTO roots (id, path, created_at) VALUES (1, '/scans', '2026-01-01T00:00:00Z');
            INSERT INTO source_files (id, root_id, rel_path, abs_path_norm, file_size, mtime_ns, sha256_head, status) VALUES (1, 1, 'analyzed.tif', '/scans/analyzed.tif', 100, 1, 'abc', 'active');
            INSERT INTO source_files (id, root_id, rel_path, abs_path_norm, file_size, mtime_ns, sha256_head, status) VALUES (2, 1, 'fresh.tif', '/scans/fresh.tif', 100, 1, 'def', 'active');
            INSERT INTO frames (source_file_id, frame_index, crop_x, recipe_json, updated_at) VALUES (1, 0, 0.1, '{"auto_levels":true}', '2026-01-02T00:00:00Z');
            INSERT INTO frames (source_file_id, frame_index, recipe_json, updated_at) VALUES (2, 0, '{}', '2026-01-02T00:00:00Z');
            """
        )
    init_schema(mig_db)
    mig_repo = CatalogRepository(mig_db)
    pending_sources = mig_repo.list_sources_for_geometry(recompute=False)
    assert [int(r["id"]) for r in pending_sources] == [2]


def test_analyze_geometry_all_failed_marks_job_failed_with_error(tmp_path: Path, monkeypatch) -> None:
    """AUD-011: 100%-failed geometry job must end in status='failed' with surfaced error details."""
    from scansieve.config import get_app_paths
    from scansieve.db.repository import CatalogRepository
    from scansieve.db.scanner import scan_root
    from scansieve.imaging.analyze import _GeometryWorkerResult, analyze_catalog_geometry

    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    tifffile.imwrite(
        scans_dir / "bad.tif",
        np.full((120, 120, 3), 30000, dtype=np.uint16),
        photometric="rgb",
        metadata=None,
    )
    paths = get_app_paths(tmp_path / "data")
    scan_root(scans_dir, paths=paths, workers=1)

    def _fail_worker(task):
        return _GeometryWorkerResult(
            source_file_id=task.source_file_id,
            is_multiframe=False,
            frames=[],
            error_message="SimulatedCorruptError: bad tile",
        )

    monkeypatch.setattr("scansieve.imaging.analyze._analyze_source_worker", _fail_worker)
    summary = analyze_catalog_geometry(paths=paths, workers=1, recompute=False)
    assert summary.errors == 1
    repo = CatalogRepository(paths.db_path)
    job = repo.list_jobs(limit=1)[0]
    assert job["status"] == "failed"
    assert "SimulatedCorruptError" in (job["message"] or "")


def test_geometry_rejects_stale_writes_and_deleted_source_mid_flight(tmp_path: Path, monkeypatch) -> None:
    """AUD-024: Mid-flight manual edits, virtual frames, or deletions must not be clobbered."""
    from scansieve.config import get_app_paths
    from scansieve.db.repository import CatalogRepository
    from scansieve.db.scanner import scan_root
    from scansieve.imaging.analyze import _analyze_source_worker, analyze_catalog_geometry

    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    for name in ("edit_me.tif", "add_vf.tif", "delete_me.tif"):
        tifffile.imwrite(
            scans_dir / name,
            np.full((120, 160, 3), 30000, dtype=np.uint16),
            photometric="rgb",
            metadata=None,
        )
    paths = get_app_paths(tmp_path / "data")
    scan_root(scans_dir, paths=paths, workers=1)
    repo = CatalogRepository(paths.db_path)

    frames_by_name = {f["filename"]: f for f in repo.list_frames(per_page=20)[0]}
    edit_fid = frames_by_name["edit_me.tif"]["id"]
    add_sf_id = frames_by_name["add_vf.tif"]["source_file_id"]
    del_root_id = frames_by_name["delete_me.tif"]["root_id"]
    del_sf_id = frames_by_name["delete_me.tif"]["source_file_id"]

    # Intercept worker to simulate concurrent user edits after snapshot capture.
    created_vf_id: list[int] = []

    def _racing_worker(task):
        res = _analyze_source_worker(task)
        if task.abs_path.name == "edit_me.tif":
            repo.update_frame(
                edit_fid,
                {"crop_x": 0.42, "crop_y": 0.12, "crop_w": 0.50, "crop_h": 0.50, "deskew_deg": 2.5},
            )
        elif task.abs_path.name == "add_vf.tif":
            vf = repo.add_virtual_frame(add_sf_id, crop_x=0.5, crop_y=0.0, crop_w=0.5, crop_h=1.0)
            created_vf_id.append(int(vf["id"]))
        elif task.abs_path.name == "delete_me.tif":
            with repo.connection() as conn:
                conn.execute("DELETE FROM source_files WHERE id = ?", (del_sf_id,))
        return res

    monkeypatch.setattr("scansieve.imaging.analyze._analyze_source_worker", _racing_worker)
    summary = analyze_catalog_geometry(paths=paths, workers=1, recompute=False)
    assert summary.errors == 0
    assert summary.analyzed == 0
    assert summary.skipped == 3
    assert del_root_id > 0

    edited = repo.get_frame_detail(edit_fid)
    assert edited is not None
    assert abs(edited["crop_x"] - 0.42) < 1e-6
    assert abs(edited["deskew_deg"] - 2.5) < 1e-6
    assert created_vf_id and repo.get_frame_detail(created_vf_id[0]) is not None


