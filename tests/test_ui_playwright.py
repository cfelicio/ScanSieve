"""Optional Playwright UI smoke suite for ScanSieve (install extra ``.[ui]`` to run)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
import tifffile

from scansieve.config import get_app_paths
from scansieve.db.repository import CatalogRepository
from scansieve.db.scanner import scan_root
from scansieve.web.app import create_server


def _seed_catalog(tmp_path: Path) -> tuple[Path, int]:
    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    img = np.full((120, 180, 3), 24000, dtype=np.uint16)
    img[12:108, 16:164, 0] = 42000
    img[12:108, 16:164, 1] = 28000
    img[12:108, 16:164, 2] = 16000
    tifffile.imwrite(scans_dir / "frame_01.tif", img, photometric="rgb", metadata=None)
    tifffile.imwrite(scans_dir / "frame_02.tif", img, photometric="rgb", metadata=None)

    data_dir = tmp_path / "data"
    paths = get_app_paths(data_dir)
    scan_root(scans_dir, paths=paths, workers=1)
    repo = CatalogRepository(paths.db_path)
    frames, _ = repo.list_frames(per_page=10)
    return data_dir, int(frames[0]["id"])


def test_ui_smoke_layouts_shortcuts_modals_and_export_bounds(tmp_path: Path) -> None:
    pw = pytest.importorskip("playwright.sync_api")

    data_dir, first_frame_id = _seed_catalog(tmp_path)
    srv = create_server(port=0, data_dir=data_dir, no_ai=True)
    port = int(srv.server_port)
    th = threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    th.start()

    console_errors: list[str] = []
    http_errors: list[str] = []
    try:
        with pw.sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on(
                "console",
                lambda msg: (
                    console_errors.append(msg.text) if msg.type == "error" else None
                ),
            )
            page.on(
                "response",
                lambda resp: (
                    http_errors.append(f"{resp.status} {resp.url}")
                    if resp.status >= 400
                    else None
                ),
            )

            base_url = f"http://127.0.0.1:{port}/"
            for vw, vh in ((1280, 800), (1440, 900), (1920, 1080)):
                page.set_viewport_size({"width": vw, "height": vh})
                page.goto(base_url, wait_until="networkidle")
                page.wait_for_selector(".thumb-card")

                # Export drawer select must stay inside its enclosing card
                page.click("#btnOpenExport")
                page.wait_for_selector("#exportModal:not(.hidden)")
                overflow = page.evaluate(
                    """() => {
                        const sel = document.getElementById("selExportCompression");
                        const card = sel.closest(".ai-section") || sel.closest(".modal-card");
                        const sr = sel.getBoundingClientRect();
                        const cr = card.getBoundingClientRect();
                        return { selRight: sr.right, cardRight: cr.right };
                    }"""
                )
                assert overflow["selRight"] <= overflow["cardRight"] + 1.0, (
                    f"Export select overflow at {vw}x{vh}: {overflow}"
                )

                # Nested folder browser Escape closes only the inline new-folder row
                page.click("#btnBrowseExportDest")
                page.wait_for_selector("#folderBrowserModal:not(.hidden)")
                page.click("#btnFbNewFolder")
                page.wait_for_selector("#fbNewFolderRow:not(.hidden)")
                page.keyboard.press("Escape")
                assert page.locator("#fbNewFolderRow").is_hidden()
                assert page.locator("#folderBrowserModal").is_visible()
                page.keyboard.press("Escape")
                assert page.locator("#folderBrowserModal").is_hidden()
                assert page.locator("#exportModal").is_visible()

                # Backdrop click closes export modal cleanly
                page.locator("#exportModal").click(position={"x": 8, "y": 8})
                assert page.locator("#exportModal").is_hidden()

            # Inspector Ctrl+R / Ctrl+C / Ctrl+A must not mutate frame state
            page.locator(".thumb-card").first.dblclick()
            page.wait_for_selector("#inspectorView:not(.hidden)")
            repo = CatalogRepository(get_app_paths(data_dir).db_path)
            before_row = repo.get_frame_with_source(first_frame_id)
            assert before_row is not None
            page.keyboard.press("Control+r")
            page.keyboard.press("Control+c")
            page.keyboard.press("Control+a")
            page.wait_for_timeout(200)
            after_row = repo.get_frame_with_source(first_frame_id)
            assert after_row is not None
            assert int(after_row["rotation_deg"]) == int(before_row["rotation_deg"])
            assert str(after_row["status"]) == str(before_row["status"])

            # Approving inside Inspector must update sidebar approved count immediately (AUD-023)
            page.click("#btnApprove")
            page.wait_for_function(
                "() => document.querySelector('[data-count=\"approved\"]').textContent.trim() === '1'"
            )

            # Root removal must succeed without ReferenceError toast (AUD-051)
            page.keyboard.press("Escape")
            page.wait_for_selector("#gridView:not(.hidden)")
            page.locator('#rootsTree button[aria-label^="Remove "]').first.click()
            page.wait_for_selector("#confirmModal:not(.hidden)")
            page.click("#btnConfirmProceed")
            page.wait_for_selector("#toast:not(.hidden)")
            toast_text = page.locator("#toast").inner_text()
            assert "Removed" in toast_text, (
                f"Unexpected root removal toast: {toast_text}"
            )
            assert "refreshGeometryStatus" not in toast_text
            assert (
                "No scan folders added yet." in page.locator("#rootsTree").inner_text()
            )

            browser.close()
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)

    assert not console_errors, f"Console errors: {console_errors}"
    assert not http_errors, f"HTTP errors: {http_errors}"
