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
