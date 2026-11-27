"""Tests for SQLite 1:N catalog scanning, unmounted-root safety, and CLI."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import tifffile
from typer.testing import CliRunner

from scansieve.cli import app
from scansieve.config import get_app_paths
from scansieve.db.repository import CatalogRepository
from scansieve.db.scanner import scan_root
from tests.test_loader import build_synthetic_adobe_rgb_icc, write_nikon_subifd_nef


def _create_sample_tree(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    icc_bytes = build_synthetic_adobe_rgb_icc()

    # 1. Nikon-style SubIFD .NEF
    nef_u16 = np.full((120, 180, 3), 30000, dtype=np.uint16)
    write_nikon_subifd_nef(root / "roll01_001.NEF", nef_u16, icc_bytes)

    # 2. Epson-style 16-bit TIFF in subfolder
    sub = root / "roll02"
    sub.mkdir()
    tiff_u16 = np.full((100, 150, 3), 24000, dtype=np.uint16)
    tifffile.imwrite(sub / "frame_02.tiff", tiff_u16, photometric="rgb", metadata=None)

    # 3. Ignored files (non-scan + AppleDouble resource fork)
    (root / "notes.txt").write_text("ignore me", encoding="utf-8")
    (root / "._roll01_001.NEF").write_bytes(b"appledouble")

    # 4. Corrupt TIFF (should log error without crashing scan)
    (root / "corrupt.tif").write_bytes(b"not actually a tiff")


def test_scan_root_incremental_skip_and_offline_restore(tmp_path: Path) -> None:
    scans_dir = tmp_path / "scans"
    _create_sample_tree(scans_dir)
    paths = get_app_paths(tmp_path / "data")

    first = scan_root(scans_dir, paths=paths, workers=2)
    assert first.root_online is True
    assert first.total_discovered == 3
    assert first.ingested == 2
    assert first.errors == 1
    assert first.skipped_unchanged == 0

    repo = CatalogRepository(paths.db_path)
    summary = repo.get_status_summary()
    assert summary["roots"]["online"] == 1
    assert summary["source_files"]["active"] == 2
    assert summary["source_files"]["error"] == 1
    assert summary["frames"]["total"] == 2

    # Second run skips unchanged active files and does not duplicate frames.
    second = scan_root(scans_dir, paths=paths, workers=2)
    assert second.ingested == 0
    assert second.skipped_unchanged == 2

    # Delete one file while root is online -> marked offline, frame preserved.
    deleted_path = scans_dir / "roll02" / "frame_02.tiff"
    backup_bytes = deleted_path.read_bytes()
    deleted_path.unlink()

    third = scan_root(scans_dir, paths=paths, workers=1)
    assert third.marked_offline == 1
    summary_after_del = repo.get_status_summary()
    assert summary_after_del["source_files"]["offline"] == 1
    assert summary_after_del["frames"]["total"] == 2

    # Restore file -> restored back to active without deleting frame.
    deleted_path.write_bytes(backup_bytes)
    fourth = scan_root(scans_dir, paths=paths, workers=1)
    assert fourth.restored_online == 1 or fourth.ingested == 1
    assert repo.get_status_summary()["source_files"]["offline"] == 0
    assert repo.get_status_summary()["frames"]["total"] == 2


def test_unmounted_root_preserves_catalog_and_user_edits(tmp_path: Path) -> None:
    scans_dir = tmp_path / "removable_drive"
    _create_sample_tree(scans_dir)
    paths = get_app_paths(tmp_path / "data")

    scan_root(scans_dir, paths=paths, workers=2)
    repo = CatalogRepository(paths.db_path)

    # Simulate user approval & manual date edit on a frame.
    with repo.connection() as conn:
        conn.execute(
            "UPDATE frames SET status = 'approved', date_iso = '1998-07-14', date_source = 'manual'"
        )

    # Simulate unmounted drive by removing the root folder entirely.
    shutil.rmtree(scans_dir)

    rescan = scan_root(scans_dir, paths=paths, workers=2)
    assert rescan.root_online is False
    assert rescan.marked_offline == 0

    summary = repo.get_status_summary()
    assert summary["roots"]["offline"] == 1
    assert summary["source_files"]["active"] == 2
    assert summary["frames"]["approved"] == 2

    with repo.connection() as conn:
        rows = conn.execute("SELECT status, date_iso, date_source FROM frames").fetchall()
        assert all(r["status"] == "approved" and r["date_iso"] == "1998-07-14" for r in rows)


def test_cli_inspect_scan_and_status(tmp_path: Path) -> None:
    runner = CliRunner()
    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    icc_bytes = build_synthetic_adobe_rgb_icc("Nikon Adobe RGB 4.0.0.3000")
    nef_path = scans_dir / "01.NEF"
    write_nikon_subifd_nef(nef_path, np.full((64, 96, 3), 20000, dtype=np.uint16), icc_bytes)

    data_dir = tmp_path / "data"

    inspect_res = runner.invoke(app, ["inspect", str(nef_path)])
    assert inspect_res.exit_code == 0
    assert "Page 0 -> SubIFD 0" in inspect_res.stdout
    assert "96 x 64 px" in inspect_res.stdout
    assert "16-bit (uint16)" in inspect_res.stdout
    assert "Nikon Adobe RGB 4.0.0.3000" in inspect_res.stdout
    assert "2015-08-05T19:40:44" in inspect_res.stdout

    scan_res = runner.invoke(app, ["scan", str(scans_dir), "--workers", "2", "--data-dir", str(data_dir)])
    assert scan_res.exit_code == 0
    assert "Ingested     : 1" in scan_res.stdout

    status_res = runner.invoke(app, ["status", "--data-dir", str(data_dir)])
    assert status_res.exit_code == 0
    assert "1 active" in status_res.stdout
    assert "1 total (1 pending" in status_res.stdout
