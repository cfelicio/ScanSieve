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
        rows = conn.execute(
            "SELECT status, date_iso, date_source FROM frames"
        ).fetchall()
        assert all(
            r["status"] == "approved" and r["date_iso"] == "1998-07-14" for r in rows
        )


def test_cli_inspect_scan_and_status(tmp_path: Path) -> None:
    runner = CliRunner()
    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    icc_bytes = build_synthetic_adobe_rgb_icc("Nikon Adobe RGB 4.0.0.3000")
    nef_path = scans_dir / "01.NEF"
    write_nikon_subifd_nef(
        nef_path, np.full((64, 96, 3), 20000, dtype=np.uint16), icc_bytes
    )

    data_dir = tmp_path / "data"

    inspect_res = runner.invoke(app, ["inspect", str(nef_path)])
    assert inspect_res.exit_code == 0
    assert "Page 0 -> SubIFD 0" in inspect_res.stdout
    assert "96 x 64 px" in inspect_res.stdout
    assert "16-bit (uint16)" in inspect_res.stdout
    assert "Nikon Adobe RGB 4.0.0.3000" in inspect_res.stdout
    assert "2015-08-05T19:40:44" in inspect_res.stdout

    scan_res = runner.invoke(
        app, ["scan", str(scans_dir), "--workers", "2", "--data-dir", str(data_dir)]
    )
    assert scan_res.exit_code == 0
    assert "Ingested     : 1" in scan_res.stdout

    status_res = runner.invoke(app, ["status", "--data-dir", str(data_dir)])
    assert status_res.exit_code == 0
    assert "1 active" in status_res.stdout
    assert "1 total (1 pending" in status_res.stdout


def test_python_m_scansieve_cli_executes_help() -> None:
    """AUD-005: python -m scansieve.cli --help must output Typer usage and exit 0."""
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "scansieve.cli", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert "scansieve" in proc.stdout.lower()


def test_scan_root_reports_discovery_oserror_and_marks_job_failed_on_crash(
    tmp_path: Path, monkeypatch
) -> None:
    """AUD-011: OSError during discovery increments errors; worker crash marks job failed."""
    from scansieve.config import get_app_paths
    from scansieve.db.repository import CatalogRepository
    from scansieve.db.scanner import scan_root

    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    bad_file = scans_dir / "unreadable.tif"
    bad_file.write_bytes(b"II*\x00")
    data_dir = tmp_path / "data"
    paths = get_app_paths(data_dir)

    def _boom_sha(_path: Path) -> str:
        raise OSError("permission denied")

    monkeypatch.setattr("scansieve.db.scanner.compute_sha256_head", _boom_sha)
    summary = scan_root(scans_dir, paths=paths, workers=1)
    assert summary.errors == 1
    repo = CatalogRepository(paths.db_path)
    jobs = repo.list_jobs(limit=5)
    assert jobs[0]["status"] == "failed"
    assert jobs[0]["failed_items"] == 1
    assert "permission denied" in (jobs[0]["message"] or "")

    # Simulate unexpected worker crash -> job must transition to failed, not stay running
    monkeypatch.undo()
    good_file = scans_dir / "ok.tif"
    good_file.write_bytes(b"II*\x00")

    def _crash_worker(_task):
        raise RuntimeError("simulated worker crash")

    monkeypatch.setattr(
        "scansieve.db.scanner._ingest_single_file_worker", _crash_worker
    )
    try:
        scan_root(scans_dir, paths=paths, workers=1)
    except RuntimeError:
        pass
    jobs_after = repo.list_jobs(limit=5)
    assert jobs_after[0]["status"] == "failed"
    assert "simulated worker crash" in (jobs_after[0]["message"] or "")


def test_init_schema_closes_connection_cleanly(tmp_path: Path) -> None:
    """AUD-018: init_schema must close its SQLite handle so DB can be removed immediately."""
    from scansieve.db.schema import init_schema

    db_path = tmp_path / "close_check.db"
    init_schema(db_path)
    db_path.unlink()
    assert not db_path.exists()


def test_memory_worker_cap_and_tight_deskew_padding() -> None:
    """AUD-025: Memory budget clamps large-image fan-out while small images stay parallel."""
    from scansieve.config import cap_workers_for_memory, estimate_image_worker_bytes
    from scansieve.imaging.geometry import FrameGeometry
    from scansieve.imaging.pipeline import apply_geometry_f32

    huge_est = estimate_image_worker_bytes(
        6000, 4000, bit_depth=16, channels=3, stage="export"
    )
    tiny_est = estimate_image_worker_bytes(
        600, 400, bit_depth=16, channels=3, stage="export"
    )
    assert huge_est > tiny_est

    # 2 GiB budget should clamp 16 huge export workers well below 16, while allowing small jobs
    budget = 2 * 1024 * 1024 * 1024
    capped_huge = cap_workers_for_memory(16, huge_est, budget_bytes=budget)
    assert 1 <= capped_huge < 16
    assert cap_workers_for_memory(16, tiny_est, budget_bytes=budget) == 16
    assert cap_workers_for_memory(16, huge_est, budget_bytes=64 * 1024 * 1024) == 1

    # Deskew with small tilt must still return exact crop shape cleanly
    img = np.full((200, 300, 3), 0.5, dtype=np.float32)
    out = apply_geometry_f32(
        img,
        FrameGeometry(crop_x=0.1, crop_y=0.1, crop_w=0.8, crop_h=0.8, deskew_deg=0.5),
    )
    assert out.shape == (160, 240, 3) and out.dtype == np.float32


def test_config_env_strip_expanduser_runtime_tmp_and_cli_flags(
    tmp_path: Path, monkeypatch
) -> None:
    """AUD-045: SCANSIEVE_DATA_DIR strips/expands ~, ensure_dirs creates tmp, CLI help & warnings."""
    from typer.testing import CliRunner

    from scansieve.cli import app
    from scansieve.config import get_app_paths

    runner = CliRunner()

    monkeypatch.setenv("SCANSIEVE_DATA_DIR", "  ~/scansieve_test_env  ")
    env_paths = get_app_paths()
    assert env_paths.data_dir == (Path.home() / "scansieve_test_env").resolve()

    paths = get_app_paths(tmp_path / "dirs_check")
    paths.ensure_dirs()
    assert paths.runtime_tmp_dir.is_dir()

    import re

    help_res = runner.invoke(
        app,
        ["export", "--help"],
        env={"NO_COLOR": "1", "TERM": "dumb"},
    )
    assert help_res.exit_code == 0
    clean_help = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", help_res.stdout)
    assert "non_rejected" in clean_help
    assert "--dated-template" in clean_help
    assert "--undated-template" in clean_help

    noai_res = runner.invoke(
        app,
        ["analyze-ai", "--no-ai", "--endpoint", "http://127.0.0.1:8080/v1"],
    )
    assert noai_res.exit_code == 0
    assert "ignored" in noai_res.output.lower()


def test_repository_chunked_in_queries_exceed_1200_items(tmp_path: Path) -> None:
    """AUD-055: Chunked IN(...) helpers handle >1,200 IDs cleanly across all repository methods."""
    from scansieve.db.repository import CatalogRepository, utc_now_iso

    repo = CatalogRepository(tmp_path / "chunk_test.db")
    root_dir = tmp_path / "root"
    root_dir.mkdir()
    root_id = repo.upsert_root(root_dir)

    count = 1250
    now = utc_now_iso()
    with repo.connection() as conn:
        conn.executemany(
            """
            INSERT INTO source_files (
                root_id, rel_path, abs_path_norm, file_size, mtime_ns, sha256_head, status
            ) VALUES (?, ?, ?, 100, 1, 'abc', 'active')
            """,
            [
                (root_id, f"f_{i:04d}.tif", str(root_dir / f"f_{i:04d}.tif"))
                for i in range(count)
            ],
        )
        sf_ids = [
            int(r["id"])
            for r in conn.execute(
                "SELECT id FROM source_files ORDER BY id ASC"
            ).fetchall()
        ]
        conn.executemany(
            """
            INSERT INTO frames (source_file_id, frame_index, updated_at, date_iso, needs_review)
            VALUES (?, 0, ?, ?, ?)
            """,
            [
                (sid, now, "1999-01-01" if i % 2 == 0 else None, 1 if i % 3 == 0 else 0)
                for i, sid in enumerate(sf_ids)
            ],
        )
        frame_ids = [
            int(r["id"])
            for r in conn.execute("SELECT id FROM frames ORDER BY id ASC").fetchall()
        ]

    rel_paths = [f"f_{i:04d}.tif" for i in range(count)]
    assert repo.mark_source_files_offline(root_id, rel_paths) == count
    assert repo.mark_source_files_active(sf_ids) == count

    revs = repo.get_frame_revisions_for_sources(sf_ids)
    assert len(revs) == count

    resolved = repo.resolve_batch_frame_ids(frame_ids=frame_ids)
    assert len(resolved) == count

    updated = repo.batch_update_frames(frame_ids, status="approved")
    assert len(updated) == count

    dated_c, review_c = repo.count_dated_and_review_frames(frame_ids)
    assert dated_c == (count + 1) // 2
    assert review_c == (count + 2) // 3

    exported = repo.list_frames_for_export(scope="selection", frame_ids=frame_ids)
    assert len(exported) == count
    assert (
        repo.count_offline_frames_for_export(scope="selection", frame_ids=frame_ids)
        == 0
    )
