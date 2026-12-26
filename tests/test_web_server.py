"""Loopback HTTP server and REST API integration tests for Phase 3."""

from __future__ import annotations

import http.client
import io
import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pytest
import tifffile
from PIL import Image

from scansieve.config import get_app_paths
from scansieve.db.repository import CatalogRepository
from scansieve.web.app import ScanSieveHTTPServer, create_server, is_valid_loopback_host
from tests.test_analyze_cli import _write_stress_folder
from tests.test_geometry import _make_textured_scene


@contextmanager
def running_server(data_dir: Path) -> Iterator[tuple[ScanSieveHTTPServer, int]]:
    server = create_server(port=0, data_dir=data_dir)
    port = int(server.server_address[1])
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    try:
        yield server, port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _http_call(
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    host_header: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    headers: dict[str, str] = {}
    raw_body: bytes | None = None
    if body is not None:
        raw_body = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if host_header is not None:
        headers["Host"] = host_header
    try:
        conn.request(method, path, body=raw_body, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


def _http_json(
    port: int,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    host_header: str | None = None,
) -> tuple[int, Any]:
    status, _, data = _http_call(port, method, path, body=body, host_header=host_header)
    return status, json.loads(data.decode("utf-8"))


def _wait_for_jobs_idle(port: int, timeout_s: float = 20.0) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status, data = _http_json(port, "GET", "/api/jobs?limit=20")
        assert status == 200
        jobs = data["jobs"]
        if jobs and data["active_count"] == 0:
            # Give chained analyze_geometry job a brief moment if scan just completed
            if jobs[0]["job_type"] == "scan" and jobs[0]["status"] == "completed":
                time.sleep(0.15)
                status2, data2 = _http_json(port, "GET", "/api/jobs?limit=20")
                assert status2 == 200
                if data2["active_count"] == 0:
                    return data2["jobs"]
            else:
                return jobs
        time.sleep(0.1)
    raise AssertionError("Timed out waiting for background jobs to finish")


def test_host_header_validation_and_static_serving(tmp_path: Path) -> None:
    assert is_valid_loopback_host("127.0.0.1:8420") is True
    assert is_valid_loopback_host("localhost:8420") is True
    assert is_valid_loopback_host("[::1]:8420") is True
    assert is_valid_loopback_host("localhost") is True
    assert is_valid_loopback_host("evil.com:8420") is False
    assert is_valid_loopback_host("localhost.evil.com:8420") is False
    assert is_valid_loopback_host("192.168.1.25:8420") is False
    assert is_valid_loopback_host(None) is False

    # Server refuses non-loopback bind host
    with pytest.raises(ValueError, match="127.0.0.1"):
        ScanSieveHTTPServer(("0.0.0.0", 0), paths=get_app_paths(tmp_path / "bad_bind"))

    with running_server(tmp_path / "data") as (_, port):
        # Allowed Host headers
        for allowed in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"):
            status, headers, body = _http_call(
                port, "GET", "/api/roots", host_header=allowed
            )
            assert status == 200
            assert "application/json" in headers["content-type"]
            assert json.loads(body)["roots"] == []

        # Rejected non-loopback Host headers
        for bad_host in (
            "evil.com",
            "192.168.1.5:8420",
            "localhost.attacker.tld",
            "127.0.0.1:99999",
        ):
            status, data = _http_json(port, "GET", "/api/roots", host_header=bad_host)
            assert status == 403
            assert "non-loopback" in data["error"]

        # Static HTML/CSS/JS serving & traversal protection
        st_html, hdr_html, body_html = _http_call(port, "GET", "/")
        assert st_html == 200
        assert "text/html" in hdr_html["content-type"]
        assert b"ScanSieve" in body_html
        assert b"btnAnalyzeAi" in body_html
        assert b"setupWizardModal" in body_html
        assert b"confirmModal" in body_html

        st_sum, sum_data = _http_json(port, "GET", "/api/summary")
        assert st_sum == 200
        assert sum_data["unanalyzed_geometry"] == 0
        assert sum_data["crop_settings"]["aspect_mode"] == "keep"

        st_cs_get, cs_get = _http_json(port, "GET", "/api/crop/settings")
        assert st_cs_get == 200
        assert cs_get["aspect_mode"] == "keep"

        st_cs_set, cs_set = _http_json(
            port, "POST", "/api/crop/settings", body={"aspect_mode": "3:2"}
        )
        assert st_cs_set == 200
        assert cs_set["aspect_mode"] == "3:2"

        st_cs_bad, _ = _http_json(
            port, "POST", "/api/crop/settings", body={"aspect_mode": "invalid_ratio"}
        )
        assert st_cs_bad == 400

        _http_json(port, "POST", "/api/crop/settings", body={"aspect_mode": "keep"})

        st_js, hdr_js, _ = _http_call(port, "GET", "/app.js")
        assert st_js == 200
        assert "javascript" in hdr_js["content-type"]

        st_css, hdr_css, _ = _http_call(port, "GET", "/styles.css")
        assert st_css == 200
        assert "text/css" in hdr_css["content-type"]

        st_trav, _, _ = _http_call(port, "GET", "/../app.py")
        assert st_trav == 404

        st_cjs, _, body_cjs = _http_call(port, "GET", "/canvas.js")
        assert st_cjs == 200
        canvas_src = body_cjs.decode("utf-8")
        assert "ctx.rotate((this.activeDeskewDeg * Math.PI) / 180);" in canvas_src
        assert "-this.activeDeskewDeg" not in canvas_src


def test_end_to_end_api_workflow(tmp_path: Path) -> None:
    scans_dir = tmp_path / "scans"
    _write_stress_folder(scans_dir)
    # Add a second subfolder with 2 frames to verify folder filtering & exact folder date propagation
    roll_b = scans_dir / "roll_b"
    roll_b.mkdir()
    for idx in range(2):
        img = np.full((300, 450, 3), 1200, dtype=np.uint16)
        img[20:280, 25:425] = _make_textured_scene(260, 400, seed=50 + idx)
        tifffile.imwrite(
            roll_b / f"frame_{idx:02d}.tif", img, photometric="rgb", metadata=None
        )

    data_dir = tmp_path / "data"
    with running_server(data_dir) as (_, port):
        # 1. POST /api/roots triggers background scan + geometry
        st, post_root = _http_json(
            port,
            "POST",
            "/api/roots",
            body={"path": str(scans_dir), "label": "Stress Roll", "auto_analyze": True},
        )
        assert st == 202
        scan_job_id = post_root["job"]["id"]
        st_job, job_rec = _http_json(port, "GET", f"/api/jobs/{scan_job_id}")
        assert st_job == 200
        assert job_rec["job_type"] == "scan"

        jobs = _wait_for_jobs_idle(port)
        assert any(j["job_type"] == "scan" and j["status"] == "completed" for j in jobs)
        assert any(
            j["job_type"] == "analyze_geometry" and j["status"] == "completed"
            for j in jobs
        )

        # 2. Check roots + folder breakdown + smart filter counts
        st_roots, roots_data = _http_json(port, "GET", "/api/roots")
        assert st_roots == 200
        assert len(roots_data["roots"]) == 1
        root = roots_data["roots"][0]
        assert root["label"] == "Stress Roll"
        # 4 single frames + 4 strip frames + 2 roll_b frames = 10 total frames
        assert root["frame_count"] == 10
        assert {f["folder"] for f in root["folders"]} == {"", "roll_b"}

        # 3. Filtering on GET /api/frames
        _, all_frames = _http_json(port, "GET", "/api/frames?per_page=50")
        assert all_frames["total"] == 10
        assert all_frames["counts"]["bw"] >= 1
        assert all_frames["counts"]["uninverted"] >= 1
        assert all_frames["counts"]["multiframe"] == 4

        _, bw_res = _http_json(port, "GET", "/api/frames?is_bw=true")
        assert bw_res["total"] >= 1
        assert all(item["is_bw"] is True for item in bw_res["items"])

        _, neg_res = _http_json(port, "GET", "/api/frames?is_uninverted_neg=true")
        assert neg_res["total"] >= 1
        neg_frame = neg_res["items"][0]
        assert neg_frame["recipe"]["invert_negative"] is True

        _, multi_res = _http_json(port, "GET", "/api/frames?is_multiframe=true")
        assert multi_res["total"] == 4

        _, roll_b_res = _http_json(port, "GET", "/api/frames?folder=roll_b")
        assert roll_b_res["total"] == 2
        assert all(item["folder"] == "roll_b" for item in roll_b_res["items"])

        # Pagination check
        _, page1 = _http_json(port, "GET", "/api/frames?per_page=3&page=1")
        _, page2 = _http_json(port, "GET", "/api/frames?per_page=3&page=2")
        assert len(page1["items"]) == 3
        assert len(page2["items"]) == 3
        assert page1["total_pages"] == 4
        assert page1["items"][0]["id"] != page2["items"][0]["id"]

        # 4. GET /api/frames/{id} & PATCH /api/frames/{id}
        daylight_frame = next(
            f for f in all_frames["items"] if f["filename"] == "01_daylight.NEF"
        )
        fid = daylight_frame["id"]
        st_det, detail = _http_json(port, "GET", f"/api/frames/{fid}")
        assert st_det == 200
        assert detail["source"]["icc_name"] == "Nikon Adobe RGB 4.0.0.3000"

        # Invalid rotation / date rejected with 400
        bad_rot_st, _ = _http_json(
            port, "PATCH", f"/api/frames/{fid}", body={"rotation_deg": 45}
        )
        assert bad_rot_st == 400
        bad_date_st, _ = _http_json(
            port, "PATCH", f"/api/frames/{fid}", body={"date_iso": "1998-99-99"}
        )
        assert bad_date_st == 400

        # Valid PATCH persists crop, deskew, rotation, recipe, date, status, and clears needs_review
        st_patch, patched = _http_json(
            port,
            "PATCH",
            f"/api/frames/{fid}",
            body={
                "crop_x": 0.1,
                "crop_y": 0.1,
                "crop_w": 0.8,
                "crop_h": 0.8,
                "deskew_deg": 1.2,
                "rotation_deg": 90,
                "recipe": {"exposure_ev": 0.75, "contrast": 0.25},
                "date_iso": "1998-07-14",
                "status": "approved",
                "clear_needs_review": True,
            },
        )
        assert st_patch == 200
        assert patched["crop_x"] == 0.1
        assert patched["deskew_deg"] == 1.2
        assert patched["rotation_deg"] == 90
        assert patched["recipe"]["exposure_ev"] == 0.75
        assert patched["date_iso"] == "1998-07-14"
        assert patched["date_source"] == "manual"
        assert patched["status"] == "approved"
        assert patched["needs_review"] is False

        # 5. Live before/after JPEG rendering & preview_recipe override
        st_b, hdr_b, bytes_before = _http_call(
            port, "GET", f"/api/frames/{fid}/render?mode=before"
        )
        st_a, hdr_a, bytes_after = _http_call(
            port, "GET", f"/api/frames/{fid}/render?mode=after"
        )
        assert st_b == 200 and hdr_b["content-type"] == "image/jpeg"
        assert st_a == 200 and hdr_a["content-type"] == "image/jpeg"

        bright_recipe = quote(
            json.dumps({"exposure_ev": 2.2, "contrast": 0.4, "auto_levels": True})
        )
        st_p, _, bytes_preview = _http_call(
            port,
            "GET",
            f"/api/frames/{fid}/render?mode=after&preview_recipe={bright_recipe}",
        )
        assert st_p == 200
        with (
            Image.open(io.BytesIO(bytes_after)) as im_a,
            Image.open(io.BytesIO(bytes_preview)) as im_p,
        ):
            arr_a = np.asarray(im_a, dtype=np.float32)
            arr_p = np.asarray(im_p, dtype=np.float32)
            assert arr_p.mean() > arr_a.mean() + 10.0

        # Ensure preview_recipe did NOT mutate SQLite
        _, after_preview_detail = _http_json(port, "GET", f"/api/frames/{fid}")
        assert after_preview_detail["recipe"]["exposure_ev"] == 0.75

        # Thumb & full source preview
        st_th, hdr_th, thumb_bytes = _http_call(port, "GET", f"/api/frames/{fid}/thumb")
        assert st_th == 200 and hdr_th["content-type"] == "image/jpeg"
        with Image.open(io.BytesIO(thumb_bytes)) as im_th:
            assert max(im_th.size) <= 400

        st_sp, hdr_sp, src_preview_bytes = _http_call(
            port, "GET", f"/api/sources/{detail['source_file_id']}/preview"
        )
        assert st_sp == 200 and hdr_sp["content-type"] == "image/jpeg"
        assert len(src_preview_bytes) > 1000

        # 6. Multi-frame add / delete virtual boxes
        single_src_id = daylight_frame["source_file_id"]
        # Deleting sole remaining frame must fail with 400
        st_del_sole, _ = _http_json(port, "DELETE", f"/api/frames/{fid}")
        assert st_del_sole == 400

        # Add a second virtual frame box on the single source
        st_add, added_res = _http_json(
            port,
            "POST",
            f"/api/sources/{single_src_id}/frames",
            body={"crop_x": 0.2, "crop_y": 0.2, "crop_w": 0.5, "crop_h": 0.5},
        )
        assert st_add == 201
        new_frame_id = added_res["frame"]["id"]
        assert len(added_res["frames"]) == 2
        assert added_res["frame"]["is_multiframe"] is True

        # Delete the added virtual frame -> back to 1 frame, is_multiframe == False
        st_del, del_res = _http_json(port, "DELETE", f"/api/frames/{new_frame_id}")
        assert st_del == 200
        assert len(del_res["remaining_frames"]) == 1
        assert del_res["remaining_frames"][0]["is_multiframe"] is False

        # 7. Batch rotate, batch apply_recipe, and folder-level date propagation
        roll_b_ids = [f["id"] for f in roll_b_res["items"]]
        st_rot, rot_res = _http_json(
            port,
            "POST",
            "/api/frames/batch",
            body={"action": "rotate", "frame_ids": roll_b_ids, "delta_deg": 90},
        )
        assert st_rot == 200 and rot_res["updated_count"] == 2

        st_rec, rec_res = _http_json(
            port,
            "POST",
            "/api/frames/batch",
            body={
                "action": "apply_recipe",
                "frame_ids": roll_b_ids,
                "source_frame_id": fid,
            },
        )
        assert st_rec == 200 and rec_res["updated_count"] == 2

        st_date, date_res = _http_json(
            port,
            "POST",
            "/api/frames/batch",
            body={
                "action": "propagate_date",
                "root_id": root["id"],
                "folder": "roll_b",
                "exact_folder": True,
                "date_iso": "1999-12-31",
            },
        )
        assert st_date == 200 and date_res["updated_count"] == 2

        # Verify SQLite state for roll_b vs root-level undated frames
        repo = CatalogRepository(get_app_paths(data_dir).db_path)
        for rb_id in roll_b_ids:
            rb_det = repo.get_frame_detail(rb_id)
            assert rb_det is not None
            assert rb_det["rotation_deg"] == 90
            assert rb_det["recipe"]["exposure_ev"] == 0.75
            assert rb_det["date_iso"] == "1999-12-31"
            assert rb_det["date_source"] == "roll_propagated"

        _, undated_res = _http_json(port, "GET", "/api/frames?date_state=undated")
        # 10 total - 1 daylight - 2 roll_b = 7 undated frames remain untouched
        assert undated_res["total"] == 7

        _, dated_res = _http_json(port, "GET", "/api/frames?date_state=dated")
        assert dated_res["total"] == 3

        # 8. Test auto_resplit on the multi-frame strip source
        strip_frame = next(
            f for f in all_frames["items"] if f["filename"] == "05_flatbed_strip.tif"
        )
        st_resplit, resplit_res = _http_json(
            port,
            "POST",
            f"/api/sources/{strip_frame['source_file_id']}/frames",
            body={"action": "auto_resplit", "force_split": True},
        )
        assert st_resplit == 200
        assert resplit_res["is_multiframe"] is True
        assert len(resplit_res["frames"]) == 4

        # 9. Test ambiguous date filter
        st_amb, amb_patched = _http_json(
            port,
            "PATCH",
            f"/api/frames/{fid}",
            body={"date_iso": "1998-07-04", "date_ambiguous": True},
        )
        assert st_amb == 200 and amb_patched["date_ambiguous"] is True
        _, amb_res = _http_json(port, "GET", "/api/frames?date_state=ambiguous")
        assert amb_res["total"] == 1
        assert amb_res["items"][0]["id"] == fid


def test_fs_roots_and_list_endpoints(tmp_path: Path) -> None:
    sub_a = tmp_path / "AlphaRoll"
    sub_b = tmp_path / "BetaRoll"
    sub_a.mkdir()
    sub_b.mkdir()
    (tmp_path / "sample.tif").write_bytes(b"II*\x00")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    with running_server(tmp_path / "data") as (_, port):
        st_roots, roots_data = _http_json(port, "GET", "/api/fs/roots")
        assert st_roots == 200
        assert len(roots_data["items"]) >= 1

        st_list, list_data = _http_json(
            port,
            "GET",
            f"/api/fs/list?path={quote(str(tmp_path))}",
        )
        assert st_list == 200
        assert list_data["scan_file_count"] == 1
        assert [it["name"] for it in list_data["items"]] == [
            "AlphaRoll",
            "BetaRoll",
            "data",
        ]

        st_bad, _ = _http_json(
            port,
            "GET",
            f"/api/fs/list?path={quote(str(tmp_path / 'does_not_exist'))}",
        )
        assert st_bad == 400

        st_mk, mk_data = _http_json(
            port,
            "POST",
            "/api/fs/mkdir",
            body={"parent_path": str(tmp_path), "name": "ExportsNew"},
        )
        assert st_mk == 201
        assert (tmp_path / "ExportsNew").is_dir()
        assert mk_data["name"] == "ExportsNew"

        st_mk_bad, _ = _http_json(
            port,
            "POST",
            "/api/fs/mkdir",
            body={"parent_path": str(tmp_path), "name": "../escape"},
        )
        assert st_mk_bad == 400


def test_csrf_protection_origin_sec_fetch_and_content_type(tmp_path: Path) -> None:
    """AUD-001: Reject cross-origin, wrong-port, cross-site, and non-JSON POST/PATCH/PUT calls."""
    with running_server(tmp_path / "data") as (_, port):

        def _raw_post(
            path: str, headers: dict[str, str], body: bytes
        ) -> tuple[int, dict]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                return resp.status, json.loads(raw.decode("utf-8"))
            finally:
                conn.close()

        # 1. Cross-origin Origin -> 403
        st, _ = _raw_post(
            "/api/crop/settings",
            {"Content-Type": "application/json", "Origin": "https://evil.example"},
            b'{"aspect_mode": "keep"}',
        )
        assert st == 403

        # 2. Wrong-port loopback Origin -> 403
        st, _ = _raw_post(
            "/api/crop/settings",
            {
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{port + 1}",
            },
            b'{"aspect_mode": "keep"}',
        )
        assert st == 403

        # 3. Sec-Fetch-Site: cross-site -> 403
        st, _ = _raw_post(
            "/api/crop/settings",
            {"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
            b'{"aspect_mode": "keep"}',
        )
        assert st == 403

        # 4. CORS-simple text/plain POST -> 415
        st, _ = _raw_post(
            "/api/crop/settings",
            {"Content-Type": "text/plain"},
            b'{"aspect_mode": "keep"}',
        )
        assert st == 415

        # 5. Valid same-origin + Sec-Fetch-Site: same-origin + application/json -> 200
        st, data = _raw_post(
            "/api/crop/settings",
            {
                "Content-Type": "application/json; charset=utf-8",
                "Origin": f"http://127.0.0.1:{port}",
                "Sec-Fetch-Site": "same-origin",
            },
            b'{"aspect_mode": "free"}',
        )
        assert st == 200
        assert data["aspect_mode"] == "free"


def test_api_type_errors_return_400_and_413_closes_connection(tmp_path: Path) -> None:
    """AUD-015: Wrong JSON field types return 400; oversized body returns 413 + Connection: close."""
    src_root = tmp_path / "scans"
    src_root.mkdir()
    tifffile.imwrite(
        src_root / "one.tif",
        np.full((120, 160, 3), (32000, 24000, 18000), dtype=np.uint16),
        photometric="rgb",
        metadata=None,
    )

    with running_server(tmp_path / "data") as (_, port):
        st, root_res = _http_json(
            port,
            "POST",
            "/api/roots",
            body={"path": str(src_root), "auto_analyze": False},
        )
        assert st == 202
        _wait_for_jobs_idle(port)

        _, frames_res = _http_json(port, "GET", "/api/frames")
        fid = frames_res["items"][0]["id"]

        st_null_rot, _ = _http_json(
            port, "PATCH", f"/api/frames/{fid}", body={"rotation_deg": None}
        )
        assert st_null_rot == 400

        st_bad_crop, _ = _http_json(
            port, "PATCH", f"/api/frames/{fid}", body={"crop_x": "bad"}
        )
        assert st_bad_crop == 400

        # Oversized Content-Length (> 8 MiB) must return 413 and Connection: close
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.putrequest("POST", "/api/crop/settings")
            conn.putheader("Host", f"127.0.0.1:{port}")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(9 * 1024 * 1024))
            conn.endheaders()
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 413
            assert (resp.getheader("Connection") or "").lower() == "close"
        finally:
            conn.close()


def test_thumbnail_invalidation_prevents_stale_cache_write(
    tmp_path: Path, monkeypatch
) -> None:
    """AUD-015: Concurrent invalidate_thumbnail during render must not leave a stale cached file."""
    import threading
    from scansieve.web import cache as web_cache

    paths = get_app_paths(tmp_path / "data")
    paths.ensure_dirs()
    proxy_cache = web_cache.ProxyMemoryCache(max_entries=2)
    started = threading.Event()
    proceed = threading.Event()

    def _slow_render(*_args, **_kwargs) -> bytes:
        started.set()
        proceed.wait(timeout=3.0)
        return b"\xff\xd8STALE_JPEG\xff\xd9"

    monkeypatch.setattr(web_cache, "render_frame_jpeg", _slow_render)
    frame_row = {"id": 42}

    holder: list[bytes] = []

    def _worker() -> None:
        holder.append(web_cache.get_or_build_thumbnail(paths, proxy_cache, frame_row))

    t = threading.Thread(target=_worker)
    t.start()
    assert started.wait(timeout=2.0)
    web_cache.invalidate_thumbnail(paths, 42)
    proceed.set()
    t.join(timeout=3.0)
    assert not t.is_alive()
    assert holder == [b"\xff\xd8STALE_JPEG\xff\xd9"]
    # Because invalidate_thumbnail bumped the generation while render was in flight,
    # the stale bytes must NOT have been persisted to disk.
    assert not web_cache.thumb_path_for_frame(paths, 42).exists()


def test_job_runner_shutdown_does_not_deadlock_during_vlm(
    tmp_path: Path, monkeypatch
) -> None:
    """AUD-002: BackgroundJobRunner.shutdown() must not deadlock when a VLM worker is active."""
    import threading
    from scansieve.web.jobs import BackgroundJobRunner

    paths = get_app_paths(tmp_path / "data")
    paths.ensure_dirs()
    repo = CatalogRepository(paths.db_path)
    runner = BackgroundJobRunner(paths, repo, no_ai=False)

    entered = threading.Event()
    release = threading.Event()

    class _FakeLlamaMgr:
        def __init__(self, *_a, **_kw) -> None:
            self.stopped = False

        def stop(self) -> None:
            self.stopped = True
            release.set()

    def _fake_analyze(**_kwargs) -> None:
        entered.set()
        release.wait(timeout=3.0)

    monkeypatch.setattr("scansieve.web.jobs.LlamaServerManager", _FakeLlamaMgr)
    monkeypatch.setattr("scansieve.web.jobs.analyze_catalog_vlm", _fake_analyze)

    runner.submit_vlm_analysis()
    assert entered.wait(timeout=3.0)

    done = threading.Event()

    def _call_shutdown() -> None:
        runner.shutdown()
        done.set()

    st = threading.Thread(target=_call_shutdown)
    st.start()
    assert done.wait(timeout=3.0), "BackgroundJobRunner.shutdown() deadlocked!"
    st.join(timeout=1.0)


def test_delete_root_removes_from_catalog_and_preserves_source_files(
    tmp_path: Path,
) -> None:
    """DELETE /api/roots/<id> removes catalog entries & cached previews without touching source files."""
    src_root = tmp_path / "scans_to_remove"
    src_root.mkdir()
    src_file = src_root / "keep_me.tif"
    tifffile.imwrite(
        src_file,
        np.full((120, 160, 3), (32000, 24000, 18000), dtype=np.uint16),
        photometric="rgb",
        metadata=None,
    )

    with running_server(tmp_path / "data") as (_, port):
        st, root_res = _http_json(
            port,
            "POST",
            "/api/roots",
            body={"path": str(src_root), "auto_analyze": False},
        )
        assert st == 202
        _wait_for_jobs_idle(port)

        root_id = root_res["root"]["id"]
        _, frames_before = _http_json(port, "GET", "/api/frames")
        assert frames_before["total"] == 1

        st_del, del_res = _http_json(port, "DELETE", f"/api/roots/{root_id}")
        assert st_del == 200
        assert del_res["deleted_root_id"] == root_id
        assert del_res["removed_frames"] == 1

        _, roots_after = _http_json(port, "GET", "/api/roots")
        assert roots_after["roots"] == []
        _, frames_after = _http_json(port, "GET", "/api/frames")
        assert frames_after["total"] == 0
        # Strict Read-Only Source Policy: original file on disk MUST remain untouched
        assert src_file.is_file()

        # Deleting a non-existent root returns 404
        st_missing, _ = _http_json(port, "DELETE", f"/api/roots/{root_id}")
        assert st_missing == 404


def test_server_startup_reconciles_interrupted_jobs(tmp_path: Path) -> None:
    """Orphaned queued/running jobs from a prior crashed/closed session are cleared on startup."""
    data_dir = tmp_path / "restart_data"
    paths = get_app_paths(data_dir)
    paths.ensure_dirs()
    repo = CatalogRepository(paths.db_path)
    j1 = repo.create_job(
        "analyze_vlm", total_items=10, message="AI 3/10", status="running"
    )
    j2 = repo.create_job("scan", total_items=5, message="Queued scan", status="queued")

    with running_server(data_dir) as (_, port):
        st, body = _http_json(port, "GET", "/api/jobs")
        assert st == 200
        assert body["active_count"] == 0
        by_id = {j["id"]: j for j in body["jobs"]}
        assert by_id[j1]["status"] == "cancelled"
        assert by_id[j1]["finished_at"] is not None
        assert "restart" in (by_id[j1]["message"] or "").lower()
        assert by_id[j2]["status"] == "cancelled"
        assert by_id[j2]["finished_at"] is not None


def test_cancel_vlm_job_endpoint_stops_active_analysis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/jobs/<id>/cancel signals cancel_event, stops llama-server, and marks job cancelled."""
    entered = threading.Event()
    cancelled_seen = threading.Event()
    stopped_llama = threading.Event()

    class _FakeLlamaMgr:
        def __init__(self, *_a, **_kw) -> None:
            self.is_running = True
            self.port = 18080

        def stop(self) -> None:
            self.is_running = False
            stopped_llama.set()

    def _fake_analyze(**kwargs) -> None:
        entered.set()
        cancel_ev = kwargs["cancel_event"]
        assert cancel_ev is not None
        if cancel_ev.wait(timeout=3.0):
            cancelled_seen.set()
        repo = CatalogRepository(kwargs["paths"].db_path)
        repo.finish_job(
            kwargs["job_id"],
            status="cancelled",
            completed_items=0,
            failed_items=0,
            message="Cancelled after 0/5 frames",
        )

    monkeypatch.setattr("scansieve.web.jobs.LlamaServerManager", _FakeLlamaMgr)
    monkeypatch.setattr("scansieve.web.jobs.analyze_catalog_vlm", _fake_analyze)

    with running_server(tmp_path / "cancel_data") as (_, port):
        st_start, start_body = _http_json(port, "POST", "/api/jobs/analyze-ai", body={})
        assert st_start == 202
        job_id = start_body["job"]["id"]
        assert entered.wait(timeout=3.0)

        st_cancel, cancel_body = _http_json(
            port, "POST", f"/api/jobs/{job_id}/cancel", body={}
        )
        assert st_cancel == 200
        assert cancel_body["job"]["id"] == job_id
        assert cancelled_seen.wait(timeout=3.0)
        assert stopped_llama.wait(timeout=3.0)

        _wait_for_jobs_idle(port)
        st_get, job_after = _http_json(port, "GET", f"/api/jobs/{job_id}")
        assert st_get == 200
        assert job_after["status"] == "cancelled"

        st_404, _ = _http_json(port, "POST", "/api/jobs/999999/cancel", body={})
        assert st_404 == 404


def test_thumbnail_cache_invalidates_on_revision_and_isolates_app_paths(
    tmp_path: Path,
) -> None:
    """AUD-037: Thumbnails reflect background revision updates and isolate lock state per data_dir."""
    from scansieve.config import get_app_paths
    from scansieve.db.repository import CatalogRepository, FrameAnalysisPayload
    from scansieve.db.scanner import scan_root
    from scansieve.web.cache import (
        ProxyMemoryCache,
        _get_thumb_state,
        get_or_build_thumbnail,
    )

    scans_a = tmp_path / "scans_a"
    scans_a.mkdir()
    img = np.full((120, 160, 3), 20000, dtype=np.uint16)
    img[20:100, 20:140] = (55000, 20000, 10000)
    tifffile.imwrite(scans_a / "sample.tif", img, photometric="rgb", metadata=None)

    paths_a = get_app_paths(tmp_path / "data_a")
    paths_b = get_app_paths(tmp_path / "data_b")
    assert _get_thumb_state(paths_a) is not _get_thumb_state(paths_b)

    scan_root(scans_a, paths=paths_a, workers=1)
    repo = CatalogRepository(paths_a.db_path)
    fid = repo.list_frames()[0][0]["id"]
    sf_id = repo.list_frames()[0][0]["source_file_id"]
    cache = ProxyMemoryCache(max_entries=4)

    before_row = repo.get_frame_with_source(fid)
    thumb_before = get_or_build_thumbnail(paths_a, cache, before_row)

    # Simulate background geometry updating crop/inversion (bumps revision)
    repo.apply_geometry_analysis(
        sf_id,
        is_multiframe=False,
        frames=[
            FrameAnalysisPayload(
                frame_index=0,
                crop_x=0.2,
                crop_y=0.2,
                crop_w=0.6,
                crop_h=0.6,
                deskew_deg=0.0,
                crop_confidence=0.95,
                is_bw=True,
                is_uninverted_neg=False,
                recipe_json='{"invert_negative": true}',
                needs_review=False,
            )
        ],
    )
    after_row = repo.get_frame_with_source(fid)
    thumb_after = get_or_build_thumbnail(paths_a, cache, after_row)
    assert thumb_after != thumb_before
    # Old revision thumbnail file cleaned up
    assert len(list(paths_a.thumbs_dir.glob(f"frame_{fid}*.jpg"))) == 1

    # evict_sources removes only targeted source_file_id
    cache.evict_sources([sf_id])
    assert len(cache._entries) == 0


def test_http_framing_rest_validation_and_fs_guards(tmp_path: Path) -> None:
    """AUD-038: Reject chunked/malformed Content-Length, bad JSON types, unbounded workers, reserved mkdir."""
    from scansieve.web.fs import create_directory

    with running_server(tmp_path / "sec_data") as (_, port):
        # Security headers present
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/", headers={"Host": f"127.0.0.1:{port}"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 200
        assert resp.getheader("X-Frame-Options") == "DENY"
        assert "frame-ancestors 'none'" in (
            resp.getheader("Content-Security-Policy") or ""
        )
        conn.close()

        # Transfer-Encoding rejected (501)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/jobs/analyze-geometry",
            body=b"0\r\n\r\n",
            headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "Transfer-Encoding": "chunked",
            },
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 501
        conn.close()

        # Non-digit Content-Length ("1_0") rejected (400)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/api/jobs/analyze-geometry")
        conn.putheader("Host", f"127.0.0.1:{port}")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", "1_0")
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400
        conn.close()

        # Unbounded workers & string frame_ids & string bool rejected (400)
        st_w, _ = _http_json(
            port,
            "POST",
            "/api/exports",
            body={"destination_path": str(tmp_path / "o"), "workers": 10000},
        )
        assert st_w == 400
        st_ids, _ = _http_json(
            port,
            "POST",
            "/api/export/preview",
            body={"destination_path": str(tmp_path / "o"), "frame_ids": "123"},
        )
        assert st_ids == 400
        st_b, _ = _http_json(
            port,
            "POST",
            "/api/jobs/analyze-geometry",
            body={"recompute": "false"},
        )
        assert st_b == 400

    # fs.create_directory guards reserved Windows names and control chars
    with pytest.raises(ValueError, match="reserved"):
        create_directory(tmp_path, "CON .txt")
    with pytest.raises(ValueError, match="control"):
        create_directory(tmp_path, "bad\nname")


def test_job_runner_rejects_non_vlm_cancel_submit_after_shutdown_and_preserves_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD-036: Active non-VLM jobs return 409 on cancel; submit after shutdown leaves no orphan rows."""
    import threading
    from scansieve.config import get_app_paths
    from scansieve.db.repository import CatalogRepository
    from scansieve.web.jobs import BackgroundJobRunner

    entered = threading.Event()
    release = threading.Event()

    def _slow_geom(**kwargs):
        repo = CatalogRepository(kwargs["paths"].db_path)
        repo.update_job(
            kwargs["job_id"],
            status="running",
            total_items=5,
            completed_items=3,
            failed_items=0,
        )
        entered.set()
        release.wait(timeout=3.0)
        raise RuntimeError("boom after progress")

    monkeypatch.setattr("scansieve.web.jobs.analyze_catalog_geometry", _slow_geom)

    paths = get_app_paths(tmp_path / "jobs_data")
    repo = CatalogRepository(paths.db_path)
    runner = BackgroundJobRunner(paths, repo, no_ai=True)
    job_id = runner.submit_geometry_analysis()
    assert entered.wait(timeout=3.0)

    # Active geometry job has no cancel hook -> must raise JobNotCancellableError (409 via API)
    from scansieve.web.jobs import JobNotCancellableError

    with pytest.raises(JobNotCancellableError):
        runner.cancel_job(job_id)

    release.set()
    runner.shutdown()

    # Partial progress (3 completed) must be preserved on failure
    after = repo.get_job(job_id)
    assert after is not None
    assert after["status"] == "failed"
    assert after["completed_items"] == 3

    # Submit after shutdown must raise without creating orphaned queued rows
    count_before = len(repo.list_jobs(limit=20))
    with pytest.raises(RuntimeError, match="shutting down"):
        runner.submit_geometry_analysis()
    assert len(repo.list_jobs(limit=20)) == count_before


def test_aud047_and_aud049_export_preset_switch_batch_types_resplit_and_keepalive(
    tmp_path: Path,
) -> None:
    """AUD-047 & AUD-049: Export preset switching, strict batch/source validation, offline auto_resplit, HTTP framing."""
    import socket
    from scansieve.db.scanner import scan_root

    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    img = np.full((64, 64, 3), 32000, dtype=np.uint16)
    tifffile.imwrite(scans_dir / "frame01.tif", img, photometric="rgb")

    data_dir = tmp_path / "data"
    paths = get_app_paths(data_dir)
    scan_root(scans_dir, paths=paths, workers=1)

    with running_server(data_dir) as (_server, port):
        # 1. AUD-047: Save 'preserve' preset, then switch to 'by_date' without templates (as app.js does)
        st1, body1 = _http_json(
            port,
            "POST",
            "/api/export/settings",
            body={
                "destination_path": str(tmp_path / "out"),
                "profile": {"folder_organization": "preserve"},
            },
        )
        assert st1 == 200
        assert body1["profile"]["folder_organization"] == "preserve"

        st2, body2 = _http_json(
            port,
            "POST",
            "/api/export/settings",
            body={"profile": {"folder_organization": "by_date"}},
        )
        assert st2 == 200
        assert body2["profile"]["folder_organization"] == "by_date"
        assert (
            body2["profile"]["dated_template"]
            == "{year}/{year}-{month}/{stem}_f{frame:02d}"
        )

        # Explicitly supplying a conflicting template with a preset must still be rejected
        st_bad, _ = _http_json(
            port,
            "POST",
            "/api/export/settings",
            body={
                "profile": {
                    "folder_organization": "by_date",
                    "dated_template": "{source_rel_dir}",
                }
            },
        )
        assert st_bad == 400

        # 2. AUD-049: Strict type validation on /api/frames/batch and /api/sources/<id>/frames
        st_f, frames_payload = _http_json(port, "GET", "/api/frames")
        assert st_f == 200
        frame = frames_payload["items"][0]
        fid = frame["id"]
        sid = frame["source_file_id"]

        for bad_batch in (
            {"action": "approve", "frame_ids": [fid], "exact_folder": "false"},
            {"action": "approve", "frame_ids": [True]},
            {"action": "rotate", "frame_ids": [fid], "rotation_deg": True},
            {"action": "rotate", "frame_ids": [fid], "delta_deg": 90.5},
            {"action": "apply_recipe", "frame_ids": [fid], "source_frame_id": True},
        ):
            st_b, _ = _http_json(port, "POST", "/api/frames/batch", body=bad_batch)
            assert st_b == 400, f"Expected 400 for {bad_batch}, got {st_b}"

        st_fs, _ = _http_json(
            port,
            "POST",
            f"/api/sources/{sid}/frames",
            body={"action": "auto_resplit", "force_split": "false"},
        )
        assert st_fs == 400

        # 3. AUD-049: auto_resplit on offline source returns 400 instead of stale 200
        repo = CatalogRepository(paths.db_path)
        with repo.connection() as conn:
            conn.execute(
                "UPDATE source_files SET status = 'offline' WHERE id = ?", (sid,)
            )
        st_off, _ = _http_json(
            port,
            "POST",
            f"/api/sources/{sid}/frames",
            body={"action": "auto_resplit", "force_split": False},
        )
        assert st_off == 400

        # 4. AUD-049: Duplicate Content-Length -> 400 + Connection: close
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
            raw_req = (
                f"POST /api/export/settings HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: 2\r\n"
                f"Content-Length: 2\r\n"
                f"\r\n{{}}"
            ).encode("ascii")
            sock.sendall(raw_req)
            resp_bytes = sock.recv(4096)
        assert b"400" in resp_bytes.splitlines()[0]
        assert b"connection: close" in resp_bytes.lower()

        # 5. AUD-049: DELETE with unread body and non-API POST 405 both close connection
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            conn.request(
                "DELETE",
                "/api/roots/999999",
                body=b"{}",
                headers={"Content-Type": "application/json"},
            )
            r_del = conn.getresponse()
            r_del.read()
            assert (r_del.getheader("Connection") or "").lower() == "close"
        finally:
            conn.close()

        conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            conn2.request(
                "POST",
                "/not-api",
                body=b"{}",
                headers={"Content-Type": "application/json"},
            )
            r_405 = conn2.getresponse()
            r_405.read()
            assert r_405.status == 405
            assert (r_405.getheader("Connection") or "").lower() == "close"
        finally:
            conn2.close()


def test_aud048_and_aud049_thumb_eviction_and_cancel_job_toctou(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD-048: evict_state=True does not resurrect deleted thumbs; AUD-049: cancel_job does not clobber finished jobs."""
    import scansieve.web.cache as cache_mod
    from scansieve.web.cache import (
        ProxyMemoryCache,
        get_or_build_thumbnail,
        invalidate_thumbnail,
        thumb_path_for_frame,
    )
    from scansieve.web.jobs import BackgroundJobRunner

    paths = get_app_paths(tmp_path / "race_data")
    paths.ensure_dirs()

    # 1. AUD-048: First render (gen_before == 0) races with invalidate_thumbnail(..., evict_state=True)
    render_started = threading.Event()
    allow_finish = threading.Event()

    def _slow_render(*_a: Any, **_kw: Any) -> bytes:
        render_started.set()
        allow_finish.wait(timeout=3.0)
        return b"\xff\xd8\xff\xd9"

    monkeypatch.setattr(cache_mod, "render_frame_jpeg", _slow_render)
    fake_row = {"id": 4242, "revision": 0}
    proxy_cache = ProxyMemoryCache()

    worker = threading.Thread(
        target=get_or_build_thumbnail,
        args=(paths, proxy_cache, fake_row),
        daemon=True,
    )
    worker.start()
    assert render_started.wait(timeout=3.0)

    invalidate_thumbnail(paths, 4242, evict_state=True)
    allow_finish.set()
    worker.join(timeout=3.0)
    assert not thumb_path_for_frame(paths, 4242, revision=0).exists()

    # 2. AUD-049: cancel_job() racing after worker finishes must not overwrite completed job as cancelled
    repo = CatalogRepository(paths.db_path)
    runner = BackgroundJobRunner(paths, repo, no_ai=True)
    job_id = repo.create_job("scan", total_items=1, message="Scanning")
    try:
        orig_get_job = repo.get_job
        calls = {"n": 0}

        def _racy_get_job(jid: int) -> dict[str, Any] | None:
            calls["n"] += 1
            res = orig_get_job(jid)
            if calls["n"] == 1:
                # Simulate worker finishing right after cancel_job()'s initial get_job()
                repo.finish_job(
                    jid,
                    status="completed",
                    completed_items=1,
                    failed_items=0,
                    message="Done",
                )
            return res

        monkeypatch.setattr(repo, "get_job", _racy_get_job)
        after = runner.cancel_job(job_id)
        assert after is not None
        assert after["status"] == "completed"
        assert after["message"] == "Done"
    finally:
        runner.shutdown()


def test_static_get_with_unread_body_closes_connection(tmp_path: Path) -> None:
    """AUD-057: Static GET/HEAD with unread Content-Length must set Connection: close."""
    with running_server(tmp_path / "data") as (_, port):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("GET", "/", body=b"unused")
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 200
            assert (resp.getheader("Connection") or "").lower() == "close"
        finally:
            conn.close()
