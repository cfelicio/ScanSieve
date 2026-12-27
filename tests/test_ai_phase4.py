"""Tests for Phase 4: AI manifest, runtime downloader/supervisor, VLM analyzer, and roll disambiguation."""

from __future__ import annotations

import base64
import hashlib
import http.client
import io
import json
import os
import socketserver
import sys
import tarfile
import threading
import time
import zipfile
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from PIL import Image
from typer.testing import CliRunner

from scansieve.ai import manifest
from scansieve.ai.analyzer import (
    REVIEW_REASON_AMBIGUOUS_DATE,
    REVIEW_REASON_BLANK_CORRUPT,
    REVIEW_REASON_LOW_ROTATION,
    analyze_catalog_vlm,
    crop_corner_for_zoom,
    rotate_image_cw,
)
from scansieve.ai.runtime import (
    AiRuntimeSettings,
    LlamaServerManager,
    download_file_with_resume,
    download_runtime_and_model,
    extract_runtime_archive,
)
from scansieve.cli import app as cli_app
from scansieve.config import get_app_paths
from scansieve.db.repository import CatalogRepository
from scansieve.db.scanner import scan_root
from scansieve.db.schema import init_schema
from scansieve.imaging.analyze import analyze_catalog_geometry
from scansieve.imaging.geometry import FrameGeometry
from scansieve.imaging.pipeline import apply_geometry_f32
from scansieve.web.app import create_server


class _FastLoopbackServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)


def _write_test_frame(
    path: Path, *, seed: int = 1, marker_corner: str = "top_left"
) -> None:
    """Create a synthetic 16-bit RGB TIFF with a distinct asymmetric marker for orientation tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    img = rng.integers(12000, 32000, size=(240, 320, 3), dtype=np.uint16)
    # Paint a bright distinct block at the requested corner inside the frame
    if marker_corner == "top_left":
        img[20:70, 20:90] = [60000, 12000, 12000]
    elif marker_corner == "top_right":
        img[20:70, 230:300] = [60000, 12000, 12000]
    elif marker_corner == "bottom_left":
        img[170:220, 20:90] = [60000, 12000, 12000]
    else:
        img[170:220, 230:300] = [60000, 12000, 12000]
    tifffile.imwrite(path, img, photometric="rgb", metadata=None)


# ---------------------------------------------------------------------------
# 1. Manifest & Hardware Detection Tests
# ---------------------------------------------------------------------------


def test_manifest_pinned_targets_and_models() -> None:
    expected_keys = {
        ("windows", "x64", "cuda"),
        ("windows", "x64", "vulkan"),
        ("windows", "x64", "cpu"),
        ("linux", "x64", "cuda"),
        ("linux", "x64", "vulkan"),
        ("linux", "x64", "cpu"),
        ("macos", "arm64", "metal"),
    }
    assert expected_keys.issubset(set(manifest.RUNTIME_MANIFEST.keys()))
    for spec in manifest.RUNTIME_MANIFEST.values():
        assert spec.archive.url.startswith("https://")
        assert len(spec.archive.sha256) == 64
        assert spec.archive.size_bytes > 0

    profiles = manifest.list_model_profiles()
    assert [p.id for p in profiles] == list(manifest.VALID_MODEL_PROFILES)
    assert {"lite", "default", "qwen3_8b", "quality", "ultra"}.issubset(
        {p.id for p in profiles}
    )
    for prof in profiles:
        assert prof.model_file.url.startswith("https://huggingface.co/")
        assert prof.mmproj_file.url.startswith("https://huggingface.co/")
        assert len(prof.model_file.sha256) == 64
        assert len(prof.mmproj_file.sha256) == 64
        assert prof.total_size_bytes > 0

    for profile_id in ("quality", "qwen3_8b", "ultra"):
        validated = AiRuntimeSettings.model_validate({"model_profile": profile_id})
        assert validated.model_profile == profile_id

    with pytest.raises(ValueError, match="Invalid model_profile"):
        AiRuntimeSettings.model_validate({"model_profile": "nonexistent_model"})


def test_hardware_detection_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    # Apple Silicon -> metal
    hw_mac = manifest.detect_hardware_capabilities(os_name="Darwin", arch="arm64")
    assert hw_mac.recommended_backend == "metal"
    assert hw_mac.metal_available is True

    # Windows + NVIDIA GPU -> cuda
    monkeypatch.setattr(
        manifest, "_probe_nvidia_gpu", lambda: (True, "RTX 4090, 24564 MiB")
    )
    monkeypatch.setattr(manifest, "_probe_vulkan", lambda _os: True)
    hw_win_nv = manifest.detect_hardware_capabilities(os_name="Windows", arch="AMD64")
    assert hw_win_nv.recommended_backend == "cuda"
    assert hw_win_nv.available_backends == ("cuda", "vulkan", "cpu")

    # Linux + Vulkan only -> vulkan
    monkeypatch.setattr(manifest, "_probe_nvidia_gpu", lambda: (False, None))
    monkeypatch.setattr(manifest, "_probe_vulkan", lambda _os: True)
    hw_lin_vk = manifest.detect_hardware_capabilities(os_name="Linux", arch="x86_64")
    assert hw_lin_vk.recommended_backend == "vulkan"
    assert hw_lin_vk.available_backends == ("vulkan", "cpu")

    # Windows + CPU fallback -> cpu
    monkeypatch.setattr(manifest, "_probe_vulkan", lambda _os: False)
    hw_cpu = manifest.detect_hardware_capabilities(os_name="Windows", arch="AMD64")
    assert hw_cpu.recommended_backend == "cpu"
    assert hw_cpu.available_backends == ("cpu",)


# ---------------------------------------------------------------------------
# 2. Downloader, Range Resume, SHA256 Verification & Safe Extraction Tests
# ---------------------------------------------------------------------------


@contextmanager
def _range_file_server(files: dict[str, bytes]):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            name = self.path.lstrip("/")
            if name not in files:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()
                return
            data = files[name]
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                start = int(range_hdr[6:].split("-")[0])
                if start >= len(data):
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.end_headers()
                    return
                slice_data = data[start:]
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header(
                    "Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}"
                )
                self.send_header("Content-Length", str(len(slice_data)))
                self.end_headers()
                self.wfile.write(slice_data)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = _FastLoopbackServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    th.start()
    try:
        yield int(srv.server_address[1])
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)


def test_download_resume_sha256_and_archive_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build synthetic zip (Windows) and tar.gz (Linux) containing llama-server
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr(f"build/bin/{exe_name}", b"fake-llama-server-binary")
        zf.writestr("build/bin/ggml.dll", b"fake-dll")
    zip_bytes = zip_buf.getvalue()

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name=f"bin/{exe_name}")
        payload = b"fake-llama-server-binary"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    tar_bytes = tar_buf.getvalue()

    model_bytes = b"GGUF" + b"\x01" * 2048
    mmproj_bytes = b"MMPR" + b"\x02" * 1024

    def sha(b: bytes) -> str:
        return hashlib.sha256(b).hexdigest()

    files = {
        "runtime.zip": zip_bytes,
        "runtime.tar.gz": tar_bytes,
        "model.gguf": model_bytes,
        "mmproj.gguf": mmproj_bytes,
    }

    with _range_file_server(files) as port:
        base = f"http://127.0.0.1:{port}"

        # Test partial .part resume
        dest_model = tmp_path / "resume_test" / "model.gguf"
        dest_model.parent.mkdir(parents=True)
        part_file = dest_model.with_name(f".{dest_model.name}.part")
        part_file.write_bytes(model_bytes[:512])

        download_file_with_resume(
            f"{base}/model.gguf",
            dest_model,
            expected_sha256=sha(model_bytes),
            expected_size=len(model_bytes),
        )
        assert dest_model.read_bytes() == model_bytes
        assert not part_file.exists()

        # Test SHA256 mismatch rejection
        bad_dest = tmp_path / "resume_test" / "bad.gguf"
        with pytest.raises(RuntimeError, match="SHA256"):
            download_file_with_resume(
                f"{base}/model.gguf",
                bad_dest,
                expected_sha256="0" * 64,
                expected_size=len(model_bytes),
            )
        assert not bad_dest.exists()

        # Test tar.gz safe extraction directly
        tar_path = tmp_path / "runtime.tar.gz"
        tar_path.write_bytes(tar_bytes)
        extract_runtime_archive(
            tar_path, tmp_path / "tar_bin", staging_root=tmp_path / "stage"
        )
        assert (tmp_path / "tar_bin" / exe_name).is_file()

        # Test full download_runtime_and_model into data/runtime/
        fake_runtime = manifest.RuntimeBinarySpec(
            id="test-cpu",
            os_name="windows" if sys.platform == "win32" else "linux",
            arch="x64",
            backend="cpu",
            release_tag="b9999",
            executable_name=exe_name,
            archive=manifest.ArchiveSpec(
                filename="runtime.zip",
                url=f"{base}/runtime.zip",
                sha256=sha(zip_bytes),
                size_bytes=len(zip_bytes),
            ),
        )
        fake_model = manifest.ModelProfileSpec(
            id="lite",
            name="Test Lite VLM",
            description="test",
            repo_id="test/repo",
            vram_estimate_gb=2.0,
            model_file=manifest.ModelFileSpec(
                role="model",
                filename="model.gguf",
                url=f"{base}/model.gguf",
                sha256=sha(model_bytes),
                size_bytes=len(model_bytes),
            ),
            mmproj_file=manifest.ModelFileSpec(
                role="mmproj",
                filename="mmproj.gguf",
                url=f"{base}/mmproj.gguf",
                sha256=sha(mmproj_bytes),
                size_bytes=len(mmproj_bytes),
            ),
        )

        import scansieve.ai.runtime as rt_mod

        monkeypatch.setattr(rt_mod, "get_runtime_spec", lambda *_a, **_kw: fake_runtime)
        monkeypatch.setattr(rt_mod, "get_model_profile", lambda *_a, **_kw: fake_model)

        paths = get_app_paths(tmp_path / "app_data")
        info = download_runtime_and_model(
            paths=paths, backend="cpu", model_profile="lite"
        )
        assert info.installed is True
        assert (paths.runtime_bin_dir / exe_name).is_file()
        assert (paths.runtime_models_dir / "model.gguf").is_file()
        assert (paths.runtime_models_dir / "mmproj.gguf").is_file()

        repo = CatalogRepository(paths.db_path)
        jobs = repo.list_jobs(limit=5)
        assert jobs[0]["job_type"] == "ai_download"
        assert jobs[0]["status"] == "completed"


# ---------------------------------------------------------------------------
# 3. LlamaServerManager Process Lifecycle & Idle Timeout Tests
# ---------------------------------------------------------------------------


def test_llama_server_supervisor_lifecycle_and_idle_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = get_app_paths(tmp_path / "sup_data")
    paths.ensure_dirs()

    fake_script = tmp_path / "fake_llama_server.py"
    fake_script.write_text(
        """
import json, socketserver, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[sys.argv.index("--port") + 1])

class FastServer(ThreadingHTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        host, p = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(p)

class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
            return
        self.send_response(404)
        self.end_headers()

srv = FastServer(("127.0.0.1", port), H)
print(f"fake llama-server listening on 127.0.0.1:{port}", flush=True)
srv.serve_forever()
""".strip(),
        encoding="utf-8",
    )

    import os

    def _fake_cmd(
        self: LlamaServerManager, port: int
    ) -> tuple[list[str], dict[str, str]]:
        return [
            sys.executable,
            str(fake_script),
            "--port",
            str(port),
        ], os.environ.copy()

    monkeypatch.setattr(LlamaServerManager, "_resolve_command_and_env", _fake_cmd)

    # Context manager startup & clean shutdown
    with LlamaServerManager(paths, idle_timeout_s=30.0, startup_timeout_s=10.0) as mgr:
        assert mgr.is_running is True
        assert mgr.port is not None
        assert mgr.base_url == f"http://127.0.0.1:{mgr.port}/v1"
        proc_ref = mgr._proc
        assert proc_ref is not None
        assert proc_ref.poll() is None

    assert mgr.is_running is False
    assert proc_ref.poll() is not None
    assert paths.llama_log_path.is_file()
    assert "listening on 127.0.0.1:" in paths.llama_log_path.read_text(encoding="utf-8")

    # Idle timeout auto-shutdown releases process cleanly
    mgr2 = LlamaServerManager(paths, idle_timeout_s=0.4, startup_timeout_s=10.0)
    mgr2.start()
    proc2 = mgr2._proc
    assert mgr2.is_running is True
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and mgr2.is_running:
        time.sleep(0.1)
    assert mgr2.is_running is False
    assert proc2 is not None and proc2.poll() is not None


# ---------------------------------------------------------------------------
# 4. Rotation Sign Convention Parity with pipeline.py
# ---------------------------------------------------------------------------


def test_rotation_sign_convention_matches_pipeline() -> None:
    # Build upright 60x100 RGB image with unique bright pixel block at TOP-LEFT (rows 0:12, cols 0:18)
    upright = np.zeros((60, 100, 3), dtype=np.float32)
    upright[0:12, 0:18] = [1.0, 0.2, 0.1]
    upright[48:60, 82:100] = [0.1, 0.9, 0.2]

    # For each clockwise correction angle needed (0, 90, 180, 270), synthesize the raw mis-oriented scan
    # by rotating the upright image by the INVERSE angle, then verify both rotate_image_cw and
    # pipeline.apply_geometry_f32 restore the exact upright array!
    cases = [
        (0, upright),
        (90, np.rot90(upright, k=1)),  # raw top points LEFT (9 o'clock) -> needs 90 CW
        (180, np.rot90(upright, k=2)),  # raw top points DOWN (6 o'clock) -> needs 180
        (
            270,
            np.rot90(upright, k=-1),
        ),  # raw top points RIGHT (3 o'clock) -> needs 270 CW (90 CCW)
    ]

    for needed_cw_deg, raw_scan in cases:
        restored_analyzer = rotate_image_cw(raw_scan, needed_cw_deg)
        restored_pipeline = apply_geometry_f32(
            raw_scan,
            FrameGeometry(
                crop_x=0.0,
                crop_y=0.0,
                crop_w=1.0,
                crop_h=1.0,
                rotation_deg=needed_cw_deg,
            ),
        )
        assert np.allclose(restored_analyzer, upright, atol=1e-6)
        assert np.allclose(restored_pipeline, upright, atol=1e-6)

    from scansieve.ai.analyzer import VlmFrameResponse

    # Verify scene_top_direction deterministically overrides sign-flipped VLM rotation_deg
    for direction, expected_deg in (
        ("up", 0),
        ("left", 90),
        ("down", 180),
        ("right", 270),
    ):
        parsed = VlmFrameResponse.model_validate(
            {
                "orientation_cue": "Test cue",
                "scene_top_direction": direction,
                "rotation_deg": (expected_deg + 180)
                % 360,  # intentionally wrong model deg
                "rotation_confidence": 0.95,
                "has_date_stamp": False,
            }
        )
        assert parsed.rotation_deg == expected_deg


# ---------------------------------------------------------------------------
# 5. Mock OpenAI VLM Server: Corner Zoom, Roll Disambiguation & Review Flags
# ---------------------------------------------------------------------------


@contextmanager
def _mock_vlm_server(responder: Any):
    requests_log: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            requests_log.append(body)

            # Decode submitted image dimensions & text prompt for test assertions
            user_content = body["messages"][1]["content"]
            prompt_text = user_content[0]["text"]
            data_url = user_content[1]["image_url"]["url"]
            b64_part = data_url.split(",", 1)[1]
            with Image.open(io.BytesIO(base64.b64decode(b64_part))) as im:
                img_size = im.size

            result_obj = responder(len(requests_log), prompt_text, img_size, body)
            payload = {
                "id": f"chatcmpl-{len(requests_log)}",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(result_obj),
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = _FastLoopbackServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    th.start()
    try:
        yield int(srv.server_address[1]), requests_log
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)


def test_vlm_analyzer_corner_zoom_and_roll_disambiguation(tmp_path: Path) -> None:
    scans = tmp_path / "scans"
    # Roll 1: YY MM DD proven by '98 07 24; '98 07 04 is ambiguous in pass 1 and must resolve to 1998-07-04
    _write_test_frame(scans / "roll_yy_mm_dd" / "01_unambig.tif", seed=10)
    _write_test_frame(scans / "roll_yy_mm_dd" / "02_ambig.tif", seed=11)
    # Roll 2: MM DD YY proven by 07 24 '98; 07 04 '98 must resolve to 1998-07-04
    _write_test_frame(scans / "roll_mm_dd_yy" / "01_unambig.tif", seed=12)
    _write_test_frame(scans / "roll_mm_dd_yy" / "02_ambig.tif", seed=13)
    # Roll 3: Date jump > 12 months + invalid calendar date + low rotation confidence + blank/corrupt
    _write_test_frame(scans / "roll_flags" / "01_base_date.tif", seed=14)
    _write_test_frame(scans / "roll_flags" / "02_jump_date.tif", seed=15)
    _write_test_frame(scans / "roll_flags" / "03_invalid_date.tif", seed=16)
    _write_test_frame(scans / "roll_flags" / "04_low_rot_blank.tif", seed=17)

    paths = get_app_paths(tmp_path / "data")
    scan_root(scans, paths=paths, workers=1)
    analyze_catalog_geometry(paths=paths, workers=1)

    repo = CatalogRepository(paths.db_path)
    frames, _ = repo.list_frames(per_page=50)
    assert len(frames) == 8

    # Inject a Phase 2 review reason on roll_mm_dd_yy/01_unambig.tif to verify VLM preserves non-VLM reasons
    target_mm = next(
        f for f in frames if f["rel_path"] == "roll_mm_dd_yy/01_unambig.tif"
    )
    repo.update_frame(
        target_mm["id"],
        {"needs_review": 1, "review_reasons_json": json.dumps(["low_crop_confidence"])},
    )

    # Script mock VLM responses in exact frame order (sorted by rel_path)
    call_seq = {"idx": 0}
    pass1_by_filename = {
        "roll_mm_dd_yy/01_unambig.tif": {
            "rotation_deg": 90,
            "rotation_confidence": 0.96,
            "has_date_stamp": True,
            "raw_date_text": "07 24 '98",
            "stamp_corner": "bottom_right",
            "parsed_year": 1998,
            "parsed_month": 7,
            "parsed_day": 24,
            "date_ambiguous": False,
            "date_confidence": 0.78,  # triggers corner zoom (<0.85) + has_date_stamp=True
            "is_blank_or_corrupt": False,
            "notes": "Portrait rotated 90 CW",
        },
        "roll_mm_dd_yy/02_ambig.tif": {
            "rotation_deg": 0,
            "rotation_confidence": 0.95,
            "has_date_stamp": True,
            "raw_date_text": "07 04 '98",
            "stamp_corner": "bottom_right",
            "parsed_year": 1998,
            "parsed_month": 4,  # intentionally guessed wrong order in pass1
            "parsed_day": 7,
            "date_ambiguous": True,
            "date_confidence": 0.91,
            "is_blank_or_corrupt": False,
            "notes": None,
        },
        "roll_yy_mm_dd/01_unambig.tif": {
            "rotation_deg": 270,
            "rotation_confidence": 0.97,
            "has_date_stamp": True,
            "raw_date_text": "'98 07 24",
            "stamp_corner": "bottom_right",
            "parsed_year": 1998,
            "parsed_month": 7,
            "parsed_day": 24,
            "date_ambiguous": False,
            "date_confidence": 0.93,
            "is_blank_or_corrupt": False,
            "notes": None,
        },
        "roll_yy_mm_dd/02_ambig.tif": {
            "rotation_deg": 180,
            "rotation_confidence": 0.94,
            "has_date_stamp": True,
            "raw_date_text": "'98 07 04",
            "stamp_corner": "bottom_right",
            "parsed_year": 1998,
            "parsed_month": 7,
            "parsed_day": 4,
            "date_ambiguous": True,
            "date_confidence": 0.89,
            "is_blank_or_corrupt": False,
            "notes": None,
        },
        "roll_flags/01_base_date.tif": {
            "rotation_deg": 0,
            "rotation_confidence": 0.95,
            "has_date_stamp": True,
            "raw_date_text": "'98 07 14",
            "stamp_corner": "bottom_right",
            "parsed_year": 1998,
            "parsed_month": 7,
            "parsed_day": 14,
            "date_ambiguous": False,
            "date_confidence": 0.92,
            "is_blank_or_corrupt": False,
            "notes": None,
        },
        "roll_flags/02_jump_date.tif": {
            "rotation_deg": 0,
            "rotation_confidence": 0.95,
            "has_date_stamp": True,
            "raw_date_text": "'01 03 20",
            "stamp_corner": "bottom_right",
            "parsed_year": 2001,
            "parsed_month": 3,
            "parsed_day": 20,
            "date_ambiguous": False,
            "date_confidence": 0.92,
            "is_blank_or_corrupt": False,
            "notes": None,
        },
        "roll_flags/03_invalid_date.tif": {
            "rotation_deg": 0,
            "rotation_confidence": 0.95,
            "has_date_stamp": True,
            "raw_date_text": "'98 02 30",
            "stamp_corner": "bottom_right",
            "parsed_year": 1998,
            "parsed_month": 2,
            "parsed_day": 30,
            "date_ambiguous": False,
            "date_confidence": 0.90,
            "is_blank_or_corrupt": False,
            "notes": None,
        },
        "roll_flags/04_low_rot_blank.tif": {
            "rotation_deg": 0,
            "rotation_confidence": 0.55,
            "has_date_stamp": False,
            "raw_date_text": None,
            "stamp_corner": None,
            "parsed_year": None,
            "parsed_month": None,
            "parsed_day": None,
            "date_ambiguous": False,
            "date_confidence": 0.0,
            "is_blank_or_corrupt": True,
            "notes": "Blank frame",
        },
    }
    ordered_keys = sorted(pass1_by_filename.keys())
    zoom_calls: list[tuple[str, tuple[int, int]]] = []
    last_key = {"k": ""}

    def responder(
        _n: int, prompt_text: str, img_size: tuple[int, int], _body: dict[str, Any]
    ) -> dict[str, Any]:
        if "full-resolution zoom" in prompt_text:
            k = last_key["k"]
            zoom_calls.append((k, img_size))
            p1 = pass1_by_filename[k]
            return {
                "has_date_stamp": True,
                "raw_date_text": p1["raw_date_text"],
                "parsed_year": p1["parsed_year"],
                "parsed_month": p1["parsed_month"],
                "parsed_day": p1["parsed_day"],
                "date_ambiguous": p1["date_ambiguous"],
                "date_confidence": max(0.91, p1["date_confidence"]),
            }
        k = ordered_keys[call_seq["idx"]]
        call_seq["idx"] += 1
        last_key["k"] = k
        return pass1_by_filename[k]

    with _mock_vlm_server(responder) as (port, req_log):
        summary = analyze_catalog_vlm(
            paths=paths,
            endpoint_url=f"http://127.0.0.1:{port}/v1",
            model_name="mock-vlm",
            verify_orientation=False,
        )

    assert summary.total_frames == 8
    assert summary.analyzed == 8
    assert summary.errors == 0
    # 7 dated frames triggered corner zoom; the 8th undated frame did NOT
    assert summary.corner_zoom_queries == 7
    assert len(zoom_calls) == 7
    assert len(req_log) == 15
    assert summary.roll_resolved_frames == 2

    by_rel = {f["rel_path"]: repo.get_frame_detail(f["id"]) for f in frames}

    # Roll MM/DD/YY resolution
    mm_unambig = by_rel["roll_mm_dd_yy/01_unambig.tif"]
    assert mm_unambig is not None
    assert mm_unambig["rotation_deg"] == 90
    assert mm_unambig["date_iso"] == "1998-07-24"
    assert mm_unambig["date_ambiguous"] is False
    # Preserved Phase 2 low_crop_confidence reason
    assert "low_crop_confidence" in mm_unambig["review_reasons"]

    mm_ambig = by_rel["roll_mm_dd_yy/02_ambig.tif"]
    assert mm_ambig is not None
    assert mm_ambig["date_iso"] == "1998-07-04"
    assert mm_ambig["date_ambiguous"] is False
    assert REVIEW_REASON_AMBIGUOUS_DATE not in mm_ambig["review_reasons"]

    # Roll YY/MM/DD resolution
    yy_ambig = by_rel["roll_yy_mm_dd/02_ambig.tif"]
    assert yy_ambig is not None
    assert yy_ambig["rotation_deg"] == 180
    assert yy_ambig["date_iso"] == "1998-07-04"
    assert yy_ambig["date_ambiguous"] is False
    assert yy_ambig["needs_review"] is False

    # Date jump > 12 months flagged
    jump_fr = by_rel["roll_flags/02_jump_date.tif"]
    assert jump_fr is not None
    assert jump_fr["needs_review"] is True
    assert REVIEW_REASON_AMBIGUOUS_DATE in jump_fr["review_reasons"]

    # Invalid calendar date rejected & flagged
    inv_fr = by_rel["roll_flags/03_invalid_date.tif"]
    assert inv_fr is not None
    assert inv_fr["date_iso"] is None
    assert inv_fr["date_ambiguous"] is True
    assert REVIEW_REASON_AMBIGUOUS_DATE in inv_fr["review_reasons"]

    # Low rotation confidence + blank/corrupt flagged
    low_fr = by_rel["roll_flags/04_low_rot_blank.tif"]
    assert low_fr is not None
    assert low_fr["needs_review"] is True
    assert REVIEW_REASON_LOW_ROTATION in low_fr["review_reasons"]
    assert REVIEW_REASON_BLANK_CORRUPT in low_fr["review_reasons"]

    # Second run with reanalyze=False skips all already analyzed frames
    with _mock_vlm_server(responder) as (port2, req_log2):
        summary2 = analyze_catalog_vlm(
            paths=paths,
            endpoint_url=f"http://127.0.0.1:{port2}/v1",
            model_name="mock-vlm",
            reanalyze=False,
        )
    assert summary2.total_frames == 0
    assert len(req_log2) == 0


def test_corner_zoom_crops_rotated_upright_corner() -> None:
    # Upright 200x300 image with bright blue patch in upright bottom_right
    upright = np.zeros((200, 300, 3), dtype=np.uint8)
    upright[160:195, 240:295] = [10, 40, 250]
    # Simulate a raw scan rotated 90 CCW (needs 90 CW to restore upright)
    raw = np.ascontiguousarray(np.rot90(upright, k=1))
    pil_raw = Image.fromarray(raw, mode="RGB")

    zoomed = crop_corner_for_zoom(pil_raw, rotation_deg=90, stamp_corner="bottom_right")
    arr = np.asarray(zoomed)
    # Bright blue marker must appear in the zoomed bottom_right crop
    assert arr[..., 2].max() > 200


def test_vlm_2x2_orientation_grid_corrects_180_to_90_and_remaps_corner(
    tmp_path: Path,
) -> None:
    scans = tmp_path / "scans_grid"
    _write_test_frame(
        scans / "portrait_sideways.tif", seed=42, marker_corner="top_right"
    )
    paths = get_app_paths(tmp_path / "data_grid")
    scan_root(scans, paths=paths, workers=1)
    analyze_catalog_geometry(paths=paths, workers=1)

    zoom_prompts: list[str] = []

    def responder(
        _n: int, prompt_text: str, img_size: tuple[int, int], _body: dict[str, Any]
    ) -> dict[str, Any]:
        if "2x2" in prompt_text or "Compare panels" in prompt_text:
            # Verify grid dimensions (near-square 2x2 montage plus label header banners)
            assert abs(img_size[0] - img_size[1]) <= 90
            return {
                "reason": "Panel B has upright subject",
                "upright_panel": "B",  # 90 deg CW
                "confidence": 0.96,
            }
        if "full-resolution zoom" in prompt_text:
            zoom_prompts.append(prompt_text)
            return {
                "has_date_stamp": True,
                "raw_date_text": "'98 07 14",
                "parsed_year": 1998,
                "parsed_month": 7,
                "parsed_day": 14,
                "date_ambiguous": False,
                "date_confidence": 0.94,
            }
        # Pass 1 wrongly guessed 180 deg + bottom_right in that 180-rotated view
        return {
            "orientation_cue": "initial guess",
            "scene_top_direction": "down",
            "rotation_deg": 180,
            "rotation_confidence": 0.85,
            "has_date_stamp": True,
            "raw_date_text": "'98 07 14",
            "stamp_corner": "bottom_right",
            "parsed_year": 1998,
            "parsed_month": 7,
            "parsed_day": 14,
            "date_ambiguous": False,
            "date_confidence": 0.72,
            "is_blank_or_corrupt": False,
            "notes": None,
        }

    with _mock_vlm_server(responder) as (port, req_log):
        summary = analyze_catalog_vlm(
            paths=paths,
            endpoint_url=f"http://127.0.0.1:{port}/v1",
            model_name="mock-vlm",
            verify_orientation=True,
        )

    assert summary.rotated_frames == 1
    assert len(req_log) == 3  # Pass 1 + 2x2 grid verify + corner zoom
    # Changing from 180 -> 90 rotates bottom_right CCW 90 deg -> top_right
    assert len(zoom_prompts) == 1
    assert "top right corner" in zoom_prompts[0]
    repo = CatalogRepository(paths.db_path)
    frames, _ = repo.list_frames()
    assert frames[0]["rotation_deg"] == 90
    assert (paths.logs_dir / "ai_analysis.log").is_file()


# ---------------------------------------------------------------------------
# 6. CLI, Web API, --no-ai Degradation, and Legacy DB Migration Tests
# ---------------------------------------------------------------------------


def test_cli_no_ai_and_endpoint_analyze(tmp_path: Path) -> None:
    runner = CliRunner()
    data_dir = tmp_path / "cli_data"

    # --no-ai works with zero runtime downloaded
    res_no_ai = runner.invoke(
        cli_app, ["analyze-ai", "--no-ai", "--data-dir", str(data_dir)]
    )
    assert res_no_ai.exit_code == 0
    assert "--no-ai" in res_no_ai.stdout
    assert not (data_dir / "runtime" / "bin").exists()

    # Scan one frame and run analyze-ai against mock endpoint
    scans = tmp_path / "cli_scans"
    _write_test_frame(scans / "sample.tif", seed=99)
    res_scan = runner.invoke(
        cli_app, ["scan", str(scans), "--workers", "1", "--data-dir", str(data_dir)]
    )
    assert res_scan.exit_code == 0

    def responder(
        _n: int, prompt_text: str, _sz: tuple[int, int], _body: dict[str, Any]
    ) -> dict[str, Any]:
        if "Compare panels" in prompt_text:
            return {
                "reason": "Panel D is upright",
                "upright_panel": "D",
                "confidence": 0.94,
            }
        return {
            "rotation_deg": 270,
            "rotation_confidence": 0.94,
            "has_date_stamp": False,
            "raw_date_text": None,
            "stamp_corner": None,
            "parsed_year": None,
            "parsed_month": None,
            "parsed_day": None,
            "date_ambiguous": False,
            "date_confidence": 0.0,
            "is_blank_or_corrupt": False,
            "notes": None,
        }

    with _mock_vlm_server(responder) as (port, _):
        res_ai = runner.invoke(
            cli_app,
            [
                "analyze-ai",
                "--endpoint",
                f"http://127.0.0.1:{port}/v1",
                "--data-dir",
                str(data_dir),
            ],
        )
    assert res_ai.exit_code == 0
    assert "Rotated        : 1" in res_ai.stdout


def test_web_ai_endpoints_and_no_ai_server_mode(tmp_path: Path) -> None:
    data_dir = tmp_path / "web_data"
    srv = create_server(port=0, data_dir=data_dir, no_ai=True)
    port = int(srv.server_address[1])
    th = threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    th.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/api/ai/status")
        r1 = conn.getresponse()
        st_data = json.loads(r1.read().decode("utf-8"))
        assert r1.status == 200
        assert st_data["no_ai"] is True
        assert st_data["effective_mode"] == "disabled"
        assert "manifest" in st_data

        # Download & analyze rejected cleanly in --no-ai mode
        conn.request(
            "POST",
            "/api/ai/download",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )
        r2 = conn.getresponse()
        r2.read()
        assert r2.status == 400

        conn.request(
            "POST",
            "/api/jobs/analyze-ai",
            body=b"{}",
            headers={"Content-Type": "application/json"},
        )
        r3 = conn.getresponse()
        r3.read()
        assert r3.status == 400

        # Save settings endpoint works cleanly (including wizard completion persistence)
        conn.request(
            "POST",
            "/api/ai/settings",
            body=json.dumps(
                {
                    "model_profile": "lite",
                    "confidence_threshold": 0.75,
                    "setup_wizard_completed": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        r4 = conn.getresponse()
        saved = json.loads(r4.read().decode("utf-8"))
        assert r4.status == 200
        assert saved["settings"]["model_profile"] == "lite"
        assert saved["settings"]["confidence_threshold"] == 0.75
        assert saved["settings"]["setup_wizard_completed"] is True
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)


def test_fresh_db_autodetects_existing_runtime_and_model_on_disk(
    tmp_path: Path,
) -> None:
    from scansieve.ai.runtime import get_runtime_status

    data_dir = tmp_path / "portable_data"
    paths = get_app_paths(data_dir)
    paths.ensure_dirs()
    init_schema(paths.db_path)
    repo = CatalogRepository(paths.db_path)

    # Simulate user wiping catalog.db while keeping data/runtime/ (e.g. quality Qwen3-VL-8B Q8_0 on disk)
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    (paths.runtime_bin_dir / exe_name).write_bytes(b"binary")
    q_spec = manifest.get_model_profile("quality")
    (paths.runtime_models_dir / q_spec.model_file.filename).write_bytes(b"gguf-bytes")
    (paths.runtime_models_dir / q_spec.mmproj_file.filename).write_bytes(
        b"mmproj-bytes"
    )

    st = get_runtime_status(paths, repo)
    assert st["installed"]["installed"] is True
    assert st["installed"]["model_profile"] == "quality"
    assert "quality" in st["installed"]["installed_profiles"]
    assert st["settings"]["model_profile"] == "quality"
    assert st["settings"]["setup_wizard_completed"] is True


def test_tar_runtime_archive_preserves_valid_symlinks_and_rejects_traversal(
    tmp_path: Path,
) -> None:
    """AUD-004: .tar.gz extraction preserves valid SONAME symlinks and rejects traversal links."""
    import io
    import tarfile
    from scansieve.ai.runtime import extract_runtime_archive

    # Valid archive with real .so + relative SONAME symlink
    good_tar = tmp_path / "llama-linux.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tf:
        payload = b"ELF_SHARED_LIB_BYTES"
        info = tarfile.TarInfo("build/libllama.so.0.0.1")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

        link = tarfile.TarInfo("build/libllama.so.0")
        link.type = tarfile.SYMTYPE
        link.linkname = "libllama.so.0.0.1"
        tf.addfile(link)

    bin_dir = tmp_path / "bin"
    extract_runtime_archive(good_tar, bin_dir=bin_dir, staging_root=tmp_path / "stage")
    assert (bin_dir / "libllama.so.0.0.1").is_file()
    soname_path = bin_dir / "libllama.so.0"
    assert soname_path.exists()
    assert soname_path.read_bytes() == b"ELF_SHARED_LIB_BYTES"

    # Malicious archive with path-traversal symlink -> must raise RuntimeError
    bad_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        evil = tarfile.TarInfo("build/evil.so")
        evil.type = tarfile.SYMTYPE
        evil.linkname = "../../etc/passwd"
        tf.addfile(evil)

    with pytest.raises(RuntimeError, match="Unsafe tar link target"):
        extract_runtime_archive(
            bad_tar, bin_dir=tmp_path / "bin2", staging_root=tmp_path / "stage2"
        )


def test_watchdog_respects_in_flight_requests_and_unregisters_atexit(
    tmp_path: Path,
) -> None:
    """AUD-010: Idle watchdog must not kill llama-server while track_request() is active."""
    import subprocess
    import sys
    import time
    from scansieve.ai.runtime import LlamaServerManager

    paths = get_app_paths(tmp_path / "data")
    paths.ensure_dirs()
    mgr = LlamaServerManager(paths, idle_timeout_s=0.35, startup_timeout_s=5.0)

    # Start a harmless sleeping child process directly to test watchdog + stop()
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=(os.name != "nt"),
    )
    with mgr._lock:
        mgr._proc = proc
        mgr._port = 19999
        mgr._last_used = time.monotonic()
        mgr._register_lifecycle_hooks()
    mgr._start_watchdog()

    try:
        with mgr.track_request():
            time.sleep(0.65)
            assert mgr.is_running, "Watchdog killed server mid-inference!"

        # After exiting track_request(), idle timeout should stop the server cleanly
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and mgr.is_running:
            time.sleep(0.05)
        assert not mgr.is_running
        assert mgr._atexit_registered is False
    finally:
        mgr.stop()


def test_external_ai_url_validation_bounded_reads_and_masked_api_key(
    tmp_path: Path, monkeypatch
) -> None:
    """AUD-016: Reject file:// URLs, cap VLM response reads, and mask external_api_key."""
    from scansieve.ai.analyzer import MAX_VLM_RESPONSE_BYTES, _post_chat_completion
    from scansieve.ai.runtime import (
        AiRuntimeSettings,
        VisionEndpointConfig,
        get_runtime_status,
        load_ai_settings,
        save_ai_settings,
    )

    with pytest.raises(ValueError, match="http:// and https://"):
        AiRuntimeSettings(mode="external", external_base_url="file:///etc/passwd")

    bad_ep = VisionEndpointConfig(base_url="file:///etc/passwd", model_name="m")
    with pytest.raises(ValueError, match="http:// and https://"):
        _post_chat_completion(
            bad_ep,
            system_prompt="s",
            user_text="u",
            image_b64="AAAA",
            schema_name="t",
            json_schema={},
        )

    # Oversized response read must fail cleanly
    class _HugeResp:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def read(self, n: int = -1) -> bytes:
            return b"x" * (MAX_VLM_RESPONSE_BYTES + 1 if n < 0 else n)

    monkeypatch.setattr(
        "scansieve.ai.analyzer._VLM_OPENER.open", lambda *_a, **_kw: _HugeResp()
    )
    ok_ep = VisionEndpointConfig(base_url="http://127.0.0.1:9999/v1", model_name="m")
    with pytest.raises(RuntimeError, match="exceeded maximum allowed size"):
        _post_chat_completion(
            ok_ep,
            system_prompt="s",
            user_text="u",
            image_b64="AAAA",
            schema_name="t",
            json_schema={},
        )

    # API key masking & preservation on unrelated settings update
    paths = get_app_paths(tmp_path / "data")
    paths.ensure_dirs()
    repo = CatalogRepository(paths.db_path)
    save_ai_settings(
        repo,
        AiRuntimeSettings(
            mode="external",
            external_base_url="https://api.example.com/v1",
            external_api_key="sk-super-secret",
        ),
    )
    status_payload = get_runtime_status(paths, repo)
    assert "external_api_key" not in status_payload["settings"]
    assert status_payload["settings"]["has_external_api_key"] is True

    # Simulate POST /api/ai/settings via ApiRouter omitting external_api_key
    from scansieve.web.cache import ProxyMemoryCache
    from scansieve.web.jobs import BackgroundJobRunner
    from scansieve.web.routes.api import ApiRouter

    runner = BackgroundJobRunner(paths, repo, no_ai=False)
    try:
        router = ApiRouter(
            paths=paths,
            repo=repo,
            proxy_cache=ProxyMemoryCache(max_entries=2),
            job_runner=runner,
            no_ai=False,
        )
        resp = router.dispatch(
            "POST",
            "/api/ai/settings",
            "",
            json.dumps({"confidence_threshold": 0.9}).encode("utf-8"),
        )
        assert resp.status == 200
        body = json.loads(resp.body.decode("utf-8"))
        assert "external_api_key" not in body["settings"]
        assert body["settings"]["has_external_api_key"] is True
        assert load_ai_settings(repo).external_api_key == "sk-super-secret"
    finally:
        runner.shutdown()


def test_quartz_date_equal_month_day_3digit_year_and_manual_preservation(
    tmp_path: Path,
) -> None:
    """AUD-017: MM==DD unambiguous, 3-digit year rejected, manual dates preserved, roll_propagated source."""
    from scansieve.ai.analyzer import (
        _resolve_single_frame_date,
        disambiguate_roll_dates,
        expand_two_digit_year,
    )

    # 1. MM == DD ('98 07 07 and 07 07 '98) must NOT be falsely flagged ambiguous
    iso1, ambig1, _ = _resolve_single_frame_date(
        has_date_stamp=True,
        raw_date_text="07 07 '98",
        parsed_year=1998,
        parsed_month=7,
        parsed_day=7,
        model_ambiguous=False,
    )
    assert iso1 == "1998-07-07"
    assert ambig1 is False

    # 2. 3-digit OCR year typo must return None
    assert expand_two_digit_year(198) is None
    assert expand_two_digit_year(98) == 1998
    assert expand_two_digit_year(4) == 2004

    # 3 & 4. Roll disambiguation sets date_source='roll_propagated' and never clobbers manual dates
    paths = get_app_paths(tmp_path / "data")
    paths.ensure_dirs()
    repo = CatalogRepository(paths.db_path)
    root_id = repo.upsert_root(tmp_path / "scans")

    def _add(rel: str, **vlm_kwargs) -> int:
        from scansieve.db.repository import SourceIngestPayload

        repo.upsert_source_and_ensure_frame(
            SourceIngestPayload(
                root_id=root_id,
                rel_path=rel,
                abs_path_norm=str(tmp_path / "scans" / rel),
                file_size=10,
                mtime_ns=1,
                sha256_head=rel,
                status="active",
            )
        )
        items, _ = repo.list_frames(per_page=50)
        fid = items[-1]["id"]
        repo.apply_vlm_frame_result(fid, **vlm_kwargs)
        return fid

    _add(
        "roll/01_unambig.tif",
        rotation_deg=0,
        rotation_confidence=0.95,
        date_raw_text="07 24 '98",
        date_iso="1998-07-24",
        date_source="vlm",
        date_ambiguous=False,
        date_confidence=0.95,
        needs_review=False,
        review_reasons=[],
        vlm_notes=None,
    )
    ambig_fid = _add(
        "roll/02_ambig.tif",
        rotation_deg=0,
        rotation_confidence=0.95,
        date_raw_text="07 04 '98",
        date_iso="1998-04-07",
        date_source="vlm",
        date_ambiguous=True,
        date_confidence=0.92,
        needs_review=True,
        review_reasons=["ambiguous_date"],
        vlm_notes=None,
    )
    manual_fid = _add(
        "roll/03_manual.tif",
        rotation_deg=0,
        rotation_confidence=0.95,
        date_raw_text=None,
        date_iso="2005-01-01",  # >12 months away, but manually set by user
        date_source="manual",
        date_ambiguous=False,
        date_confidence=1.0,
        needs_review=False,
        review_reasons=[],
        vlm_notes=None,
    )

    resolved = disambiguate_roll_dates(
        repo, {(root_id, "roll")}, confidence_threshold=0.80
    )
    assert resolved == 1

    ambig_after = repo.get_frame_detail(ambig_fid)
    assert ambig_after is not None
    assert ambig_after["date_iso"] == "1998-07-04"
    assert ambig_after["date_source"] == "roll_propagated"
    assert ambig_after["date_ambiguous"] is False

    manual_after = repo.get_frame_detail(manual_fid)
    assert manual_after is not None
    assert manual_after["date_iso"] == "2005-01-01"
    assert manual_after["date_source"] == "manual"
    assert manual_after["needs_review"] is False


def test_vlm_batch_all_failed_marks_job_failed_with_error(
    tmp_path: Path, monkeypatch
) -> None:
    """AUD-011: 100%-failed VLM batch must finish with status='failed' and error details."""
    from scansieve.ai.analyzer import analyze_catalog_vlm
    from scansieve.db.scanner import scan_root

    scans_dir = tmp_path / "scans"
    scans_dir.mkdir()
    tifffile.imwrite(
        scans_dir / "f1.tif",
        np.full((120, 160, 3), 30000, dtype=np.uint16),
        photometric="rgb",
        metadata=None,
    )
    paths = get_app_paths(tmp_path / "data")
    scan_root(scans_dir, paths=paths, workers=1)

    monkeypatch.setattr(
        "scansieve.ai.analyzer.analyze_single_frame",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("mock endpoint 503")),
    )
    summary = analyze_catalog_vlm(
        paths=paths,
        endpoint_url="http://127.0.0.1:19998/v1",
        model_name="mock",
    )
    assert summary.analyzed == 0
    assert summary.errors == 1
    repo = CatalogRepository(paths.db_path)
    job = repo.list_jobs(limit=1)[0]
    assert job["status"] == "failed"
    assert "mock endpoint 503" in (job["message"] or "")


def test_vlm_response_models_normalize_percentage_confidence() -> None:
    """VLM models returning 0-100 confidence (e.g. 100 or '95%') must normalize to [0.0, 1.0]."""
    from scansieve.ai.analyzer import (
        CornerDateResponse,
        OrientationGridResponse,
        VlmFrameResponse,
    )

    grid = OrientationGridResponse.model_validate(
        {"upright_panel": " b ", "confidence": 100}
    )
    assert grid.upright_panel == "B"
    assert grid.confidence == 1.0

    grid_pct = OrientationGridResponse.model_validate(
        {"upright_panel": "A", "confidence": "92%"}
    )
    assert abs(grid_pct.confidence - 0.92) < 1e-6

    frame = VlmFrameResponse.model_validate(
        {
            "rotation_deg": "90",
            "rotation_confidence": 95,
            "has_date_stamp": False,
            "stamp_corner": "",
            "date_confidence": 85,
        }
    )
    assert frame.rotation_deg == 90
    assert abs(frame.rotation_confidence - 0.95) < 1e-6
    assert abs(frame.date_confidence - 0.85) < 1e-6
    assert frame.stamp_corner is None

    corner = CornerDateResponse.model_validate(
        {"has_date_stamp": True, "date_confidence": 100}
    )
    assert corner.date_confidence == 1.0

    # Omitted required-looking fields fall back conservatively instead of raising ValidationError
    partial_frame = VlmFrameResponse.model_validate(
        {"orientation_cue": "Trees upright", "is_blank_or_corrupt": False}
    )
    assert partial_frame.rotation_deg == 0
    assert partial_frame.rotation_confidence == 0.0
    assert partial_frame.has_date_stamp is False
    partial_grid = OrientationGridResponse.model_validate({"reason": "uncertain"})
    assert partial_grid.upright_panel == "unclear"


def test_vlm_orientation_disagreement_and_unclear_flag_low_rotation_confidence(
    tmp_path: Path,
) -> None:
    """Grid disagreement with < 0.90 confidence or 'unclear' flags low_rotation_confidence; >= 0.90 grid wins cleanly."""
    scans = tmp_path / "scans_uncertain"
    _write_test_frame(scans / "01_disagree_shaky.tif", seed=51)
    _write_test_frame(scans / "02_disagree_confident.tif", seed=52)
    _write_test_frame(scans / "03_unclear.tif", seed=53)
    paths = get_app_paths(tmp_path / "data_uncertain")
    scan_root(scans, paths=paths, workers=1)
    analyze_catalog_geometry(paths=paths, workers=1)

    call_idx = {"n": 0}

    def responder(
        _n: int, prompt_text: str, _img_size: tuple[int, int], _body: dict[str, Any]
    ) -> dict[str, Any]:
        if "Compare panels" in prompt_text:
            if call_idx["n"] == 1:
                # Disagrees with Pass 1 (90 -> 270) and grid confidence 0.85 (< 0.90) -> should flag review
                return {
                    "reason": "Panel D looks upright",
                    "upright_panel": "D",
                    "confidence": 0.85,
                }
            if call_idx["n"] == 2:
                # Disagrees with Pass 1 (0 -> 90) but grid is strongly confident (0.96 >= 0.90) -> trust cleanly
                return {
                    "reason": "Panel B clearly upright",
                    "upright_panel": "B",
                    "confidence": 0.96,
                }
            return {
                "reason": "Ambiguous abstract scene",
                "upright_panel": "unclear",
                "confidence": 0.90,
            }
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return {
                "scene_top_direction": "left",
                "rotation_deg": 90,
                "rotation_confidence": 0.95,
                "has_date_stamp": False,
                "date_confidence": 0.95,
            }
        if call_idx["n"] == 2:
            return {
                "scene_top_direction": "up",
                "rotation_deg": 0,
                "rotation_confidence": 0.95,
                "has_date_stamp": False,
                "date_confidence": 0.95,
            }
        return {
            "scene_top_direction": "unclear",
            "rotation_deg": 0,
            "rotation_confidence": 0.95,
            "has_date_stamp": False,
            "date_confidence": 0.95,
        }

    with _mock_vlm_server(responder) as (port, _):
        analyze_catalog_vlm(
            paths=paths,
            endpoint_url=f"http://127.0.0.1:{port}/v1",
            model_name="mock-vlm",
            confidence_threshold=0.80,
            corner_zoom=False,
        )

    repo = CatalogRepository(paths.db_path)
    items, _ = repo.list_frames(per_page=10)
    by_name = {
        Path(it["rel_path"]).name: repo.get_frame_detail(it["id"]) for it in items
    }

    shaky = by_name["01_disagree_shaky.tif"]
    assert shaky is not None
    assert shaky["rotation_deg"] == 270
    assert shaky["needs_review"] is True
    assert REVIEW_REASON_LOW_ROTATION in shaky["review_reasons"]

    confident = by_name["02_disagree_confident.tif"]
    assert confident is not None
    assert confident["rotation_deg"] == 90
    assert REVIEW_REASON_LOW_ROTATION not in confident["review_reasons"]

    unc = by_name["03_unclear.tif"]
    assert unc is not None
    assert unc["needs_review"] is True
    assert REVIEW_REASON_LOW_ROTATION in unc["review_reasons"]


def test_preferred_date_format_resolves_space_padded_and_ambiguous_stamps() -> None:
    """User-configured quartz date_format resolves space-padded and ambiguous stamps cleanly."""
    from scansieve.ai.analyzer import _resolve_single_frame_date

    # Default AiRuntimeSettings date_format is 'auto'
    default_cfg = AiRuntimeSettings()
    assert default_cfg.date_format == "auto"

    # Space-padded single-digit YY MM DD stamp ('01 7 8 -> 2001-07-08)
    iso, ambig, fmt = _resolve_single_frame_date(
        has_date_stamp=True,
        raw_date_text="'01  7  8",
        parsed_year=2001,
        parsed_month=7,
        parsed_day=8,
        model_ambiguous=True,
        preferred_format="YY_MM_DD",
    )
    assert iso == "2001-07-08"
    assert ambig is False
    assert fmt == "YY_MM_DD"

    # Ambiguous 07 04 '98 resolved directly when user picks DD_MM_YY or MM_DD_YY
    iso_dmy, ambig_dmy, fmt_dmy = _resolve_single_frame_date(
        has_date_stamp=True,
        raw_date_text="07 04 '98",
        parsed_year=1998,
        parsed_month=7,
        parsed_day=4,
        model_ambiguous=True,
        preferred_format="DD_MM_YY",
    )
    assert iso_dmy == "1998-04-07"
    assert ambig_dmy is False
    assert fmt_dmy == "DD_MM_YY"

    iso_mdy, ambig_mdy, fmt_mdy = _resolve_single_frame_date(
        has_date_stamp=True,
        raw_date_text="07 04 '98",
        parsed_year=1998,
        parsed_month=7,
        parsed_day=4,
        model_ambiguous=True,
        preferred_format="MM_DD_YY",
    )
    assert iso_mdy == "1998-07-04"
    assert ambig_mdy is False
    assert fmt_mdy == "MM_DD_YY"

    # Auto mode keeps ambiguous stamps flagged as ambiguous
    _, ambig_auto, _ = _resolve_single_frame_date(
        has_date_stamp=True,
        raw_date_text="07 04 '98",
        parsed_year=1998,
        parsed_month=7,
        parsed_day=4,
        model_ambiguous=True,
        preferred_format="auto",
    )
    assert ambig_auto is True


def test_vlm_and_roll_date_reject_stale_mid_flight_manual_edits(tmp_path: Path) -> None:
    """AUD-024: VLM and roll-date SQL guards must preserve mid-flight and pre-existing manual edits."""
    from scansieve.db.repository import CatalogRepository, SourceIngestPayload

    repo = CatalogRepository(tmp_path / "catalog.db")
    rid = repo.upsert_root(tmp_path)
    sf_id = repo.upsert_source_and_ensure_frame(
        SourceIngestPayload(
            root_id=rid,
            rel_path="01.tif",
            abs_path_norm=str(tmp_path / "01.tif"),
            file_size=10,
            mtime_ns=1,
            sha256_head="abc",
            status="active",
            width=100,
            height=100,
            bit_depth=16,
            channels=3,
        )
    )
    assert sf_id > 0
    row = repo.list_frames_for_vlm(reanalyze=False)[0]
    fid = int(row["id"])
    snap_rev = int(row["revision"])

    # Simulate manual edit after snapshot capture
    repo.update_frame(
        fid, {"rotation_deg": 90, "date_iso": "2024-01-02", "date_source": "manual"}
    )
    applied_stale = repo.apply_vlm_frame_result(
        fid,
        rotation_deg=270,
        rotation_confidence=0.9,
        date_raw_text="98 07 24",
        date_iso="1998-07-24",
        date_source="vlm",
        date_ambiguous=False,
        date_confidence=0.9,
        needs_review=False,
        review_reasons=[],
        vlm_notes="stale",
        expected_revision=snap_rev,
    )
    assert applied_stale is False
    after = repo.get_frame_detail(fid)
    assert after is not None
    assert after["rotation_deg"] == 90
    assert after["date_iso"] == "2024-01-02"
    assert after["date_source"] == "manual"

    # Roll-date pass must never overwrite manual date even without expected_revision
    assert (
        repo.update_frame_roll_date(
            fid,
            date_iso="1999-05-06",
            date_source="roll_propagated",
            date_ambiguous=False,
            needs_review=False,
            review_reasons=[],
        )
        is False
    )
    assert repo.get_frame_detail(fid)["date_iso"] == "2024-01-02"

    # Fresh revision re-analyze still preserves pre-existing manual date while allowing rotation update
    fresh_rev = int(repo.list_frames_for_vlm(reanalyze=True)[0]["revision"])
    assert (
        repo.apply_vlm_frame_result(
            fid,
            rotation_deg=180,
            rotation_confidence=0.95,
            date_raw_text="98 07 24",
            date_iso="1998-07-24",
            date_source="vlm",
            date_ambiguous=False,
            date_confidence=0.9,
            needs_review=False,
            review_reasons=[],
            vlm_notes="fresh",
            expected_revision=fresh_rev,
        )
        is True
    )
    after_fresh = repo.get_frame_detail(fid)
    assert after_fresh is not None
    assert after_fresh["rotation_deg"] == 180
    assert after_fresh["date_iso"] == "2024-01-02"
    assert after_fresh["date_source"] == "manual"


def test_external_ai_key_isolation_redirect_guard_and_error_redaction(
    tmp_path: Path,
) -> None:
    """AUD-035: Never leak external_api_key to override origins, redirects, or error text."""
    import urllib.error
    import urllib.request
    from scansieve.ai.analyzer import (
        _SafeVlmRedirectHandler,
        _redact_error_text,
        _resolve_endpoint_for_run,
    )
    from scansieve.ai.runtime import AiRuntimeSettings, validate_http_url
    from scansieve.config import get_app_paths

    paths = get_app_paths(tmp_path / "data")
    settings = AiRuntimeSettings(
        mode="external",
        external_base_url="https://api.example.com/v1",
        external_model="qwen-vl",
        external_api_key="sk-super-secret-123",
    )

    # Different-origin override must NOT receive stored api_key
    ep_other, _ = _resolve_endpoint_for_run(
        paths, settings, endpoint_url="https://evil.example.org/v1"
    )
    assert ep_other.api_key is None

    # Same-origin override keeps stored api_key
    ep_same, _ = _resolve_endpoint_for_run(
        paths, settings, endpoint_url="https://api.example.com/v2"
    )
    assert ep_same.api_key == "sk-super-secret-123"

    # Redirect handler blocks HTTPS -> HTTP downgrade and strips Authorization cross-origin
    handler = _SafeVlmRedirectHandler()
    orig_req = urllib.request.Request(
        "https://api.example.com/v1/chat/completions",
        data=b"{}",
        headers={"Authorization": "Bearer sk-super-secret-123"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError, match="downgrade"):
        handler.redirect_request(
            orig_req,
            None,
            302,
            "Found",
            {},
            "http://api.example.com/v1/chat/completions",
        )

    with pytest.raises(urllib.error.HTTPError, match="unsafe redirect"):
        handler.redirect_request(orig_req, None, 302, "Found", {}, "file:///etc/passwd")

    redir = handler.redirect_request(
        orig_req, None, 302, "Found", {}, "https://other.example.org/v1/chat"
    )
    assert redir is not None
    assert "Authorization" not in redir.headers
    assert "Authorization" not in redir.unredirected_hdrs

    # Error redaction strips raw secret and Bearer/token patterns and caps length
    noisy = "Auth failed: Bearer sk-abc999 and raw sk-super-secret-123 " + ("x" * 600)
    redacted = _redact_error_text(noisy, "sk-super-secret-123", max_len=120)
    assert "sk-super-secret-123" not in redacted
    assert "sk-abc999" not in redacted
    assert "[REDACTED]" in redacted
    assert len(redacted) <= 123

    # URL validator rejects userinfo@ and control chars
    with pytest.raises(ValueError, match="credentials"):
        validate_http_url("https://user:pass@api.example.com/v1")
    with pytest.raises(ValueError, match="control"):
        validate_http_url("https://api.example.com/v1\nX-Injected: 1")


def test_download_user_agent_matches_package_version() -> None:
    """AUD-033: Outbound AI downloads must advertise the current package version."""
    from scansieve import __version__
    from scansieve.ai.runtime import _USER_AGENT

    assert _USER_AGENT == f"ScanSieve/{__version__}"


def test_runtime_archive_chained_symlinks_4xx_content_range_and_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD-041: Chained SONAME symlinks, 4xx fail-fast, Content-Range validation, cleanup, and safe settings."""
    import stat
    from scansieve.ai.runtime import (
        AI_SETTINGS_KEY,
        extract_runtime_archive,
        get_runtime_status,
        load_ai_settings,
    )

    # 1. Reverse-ordered chained SONAME symlinks resolve to a working file
    chained_tar = tmp_path / "chained.tar.gz"
    with tarfile.open(chained_tar, "w:gz") as tf:
        link_top = tarfile.TarInfo("build/libllama.so")
        link_top.type = tarfile.SYMTYPE
        link_top.linkname = "libllama.so.0"
        tf.addfile(link_top)

        link_mid = tarfile.TarInfo("build/libllama.so.0")
        link_mid.type = tarfile.SYMTYPE
        link_mid.linkname = "libllama.so.0.0.1"
        tf.addfile(link_mid)

        payload = b"REAL_LIB_DATA"
        real = tarfile.TarInfo("build/libllama.so.0.0.1")
        real.size = len(payload)
        tf.addfile(real, io.BytesIO(payload))

    out_bin = tmp_path / "chained_bin"
    extract_runtime_archive(chained_tar, out_bin, staging_root=tmp_path / "stage_c")
    assert (out_bin / "libllama.so").read_bytes() == b"REAL_LIB_DATA"
    assert (out_bin / "libllama.so.0").read_bytes() == b"REAL_LIB_DATA"

    # 2. Basename collision across directories raises
    collide_tar = tmp_path / "collide.tar.gz"
    with tarfile.open(collide_tar, "w:gz") as tf:
        for rel in ("a/dup.so", "b/dup.so"):
            info = tarfile.TarInfo(rel)
            info.size = 3
            tf.addfile(info, io.BytesIO(b"abc"))
    with pytest.raises(RuntimeError, match="collision"):
        extract_runtime_archive(
            collide_tar, tmp_path / "collide_bin", staging_root=tmp_path / "stage_col"
        )

    # 3. Zip symlink entries are skipped rather than materialized as regular files
    sym_zip = tmp_path / "sym.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("bin/evil_link")
        zi.create_system = 3
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
        zf.writestr("bin/ok.dll", b"ok")
    sym_bin = tmp_path / "sym_bin"
    extract_runtime_archive(sym_zip, sym_bin, staging_root=tmp_path / "stage_sym")
    assert (sym_bin / "ok.dll").is_file()
    assert not (sym_bin / "evil_link").exists()

    # 4. HTTP 404 fails fast (1 attempt), bad Content-Range restarts cleanly, corrupt .part retries
    full_data = b"0123456789ABCDEF" * 16
    good_sha = hashlib.sha256(full_data).hexdigest()
    hits = {"missing": 0, "bad_cr": 0}

    class FlakyHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/missing":
                hits["missing"] += 1
                self.send_response(404)
                self.end_headers()
                return
            if self.path == "/bad_cr":
                hits["bad_cr"] += 1
                if self.headers.get("Range") and hits["bad_cr"] == 1:
                    self.send_response(206)
                    self.send_header(
                        "Content-Range",
                        f"bytes 0-{len(full_data) - 1}/{len(full_data)}",
                    )
                    self.send_header("Content-Length", str(len(full_data)))
                    self.end_headers()
                    self.wfile.write(full_data)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(full_data)))
                self.end_headers()
                self.wfile.write(full_data)
                return
            self.send_response(404)
            self.end_headers()

    srv = _FastLoopbackServer(("127.0.0.1", 0), FlakyHandler)
    th = threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    th.start()
    try:
        port = int(srv.server_address[1])
        base = f"http://127.0.0.1:{port}"
        with pytest.raises(RuntimeError, match="HTTP 404"):
            download_file_with_resume(
                f"{base}/missing", tmp_path / "m.bin", max_retries=3
            )
        assert hits["missing"] == 1

        dest_cr = tmp_path / "cr.bin"
        dest_cr.with_name(".cr.bin.part").write_bytes(full_data[:10])
        download_file_with_resume(
            f"{base}/bad_cr",
            dest_cr,
            expected_sha256=good_sha,
            expected_size=len(full_data),
        )
        assert dest_cr.read_bytes() == full_data

        dest_corrupt = tmp_path / "corrupt.bin"
        dest_corrupt.with_name(".corrupt.bin.part").write_bytes(b"X" * len(full_data))
        download_file_with_resume(
            f"{base}/bad_cr",
            dest_corrupt,
            expected_sha256=good_sha,
            expected_size=len(full_data),
        )
        assert dest_corrupt.read_bytes() == full_data
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)

    # 5. Corrupt settings preserve safe mode instead of resetting to managed
    data_dir = tmp_path / "safe_settings"
    paths = get_app_paths(data_dir)
    paths.ensure_dirs()
    init_schema(paths.db_path)
    repo = CatalogRepository(paths.db_path)
    repo.set_setting(
        AI_SETTINGS_KEY, {"mode": "disabled", "confidence_threshold": "not-a-float"}
    )
    assert load_ai_settings(repo).mode == "disabled"
    repo.set_setting(AI_SETTINGS_KEY, {"mode": "external", "ctx_size": 999999})
    assert load_ai_settings(repo).mode == "external"
    repo.set_setting(AI_SETTINGS_KEY, "corrupt-scalar")
    assert load_ai_settings(repo).mode == "disabled"

    # 6. get_runtime_status does not write to SQLite on a fresh DB
    fresh_paths = get_app_paths(tmp_path / "fresh_ro")
    fresh_paths.ensure_dirs()
    init_schema(fresh_paths.db_path)
    fresh_repo = CatalogRepository(fresh_paths.db_path)
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    (fresh_paths.runtime_bin_dir / exe_name).write_bytes(b"bin")
    q_spec = manifest.get_model_profile("quality")
    (fresh_paths.runtime_models_dir / q_spec.model_file.filename).write_bytes(b"gguf")
    (fresh_paths.runtime_models_dir / q_spec.mmproj_file.filename).write_bytes(
        b"mmproj"
    )
    st = get_runtime_status(fresh_paths, fresh_repo)
    assert st["settings"]["model_profile"] == "quality"
    assert fresh_repo.get_setting(AI_SETTINGS_KEY) is None

    # 7. Extraction failure removes downloaded archive temp file
    bad_arc_paths = get_app_paths(tmp_path / "extract_fail")
    bad_arc_paths.ensure_dirs()
    init_schema(bad_arc_paths.db_path)
    bad_zip = tmp_path / "bad_runtime.zip"
    bad_zip.write_bytes(b"not-a-zip")
    import scansieve.ai.runtime as rt_mod

    fake_spec = manifest.RuntimeBinarySpec(
        id="test-bad",
        os_name="windows" if sys.platform == "win32" else "linux",
        arch="x64",
        backend="cpu",
        release_tag="b12780",
        executable_name=exe_name,
        archive=manifest.ArchiveSpec(
            filename="bad_runtime.zip",
            url="http://127.0.0.1:9/bad_runtime.zip",
            sha256=hashlib.sha256(b"not-a-zip").hexdigest(),
            size_bytes=len(b"not-a-zip"),
        ),
    )
    monkeypatch.setattr(rt_mod, "get_runtime_spec", lambda *_a, **_kw: fake_spec)
    monkeypatch.setattr(
        rt_mod,
        "download_file_with_resume",
        lambda _url, dest, **_kw: (dest.write_bytes(b"not-a-zip"), dest)[1],
    )
    with pytest.raises(zipfile.BadZipFile):
        download_runtime_and_model(
            paths=bad_arc_paths, backend="cpu", model_profile="lite"
        )
    assert not (bad_arc_paths.runtime_tmp_dir / "bad_runtime.zip").exists()

    # 8. Explicit backend skips host GPU probes
    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("GPU probe should not run for explicit backend")

    monkeypatch.setattr(manifest, "_probe_nvidia_gpu", _boom)
    monkeypatch.setattr(manifest, "_probe_vulkan", _boom)
    cpu_spec = manifest.get_runtime_spec("cpu", os_name="linux", arch="x64")
    assert cpu_spec.backend == "cpu"
    assert cpu_spec.os_name == "linux"


def test_llama_server_manager_races_backend_override_and_log_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD-042: Stop interrupts health wait promptly, Popen error closes log, explicit cpu wins, signal-safe."""
    import signal
    import subprocess
    import scansieve.ai.runtime as rt_mod

    paths = get_app_paths(tmp_path / "mgr_races")
    paths.ensure_dirs()

    # 1. Explicit backend="cpu" overrides installed manifest backend="cuda" (-ngl 0)
    exe_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    (paths.runtime_bin_dir / exe_name).write_bytes(b"bin")
    spec = manifest.get_model_profile("lite")
    (paths.runtime_models_dir / spec.model_file.filename).write_bytes(b"gguf")
    (paths.runtime_models_dir / spec.mmproj_file.filename).write_bytes(b"mmproj")
    (paths.runtime_dir / "installed.json").write_text(
        json.dumps(
            {"backend": "cuda", "model_profile": "lite", "release_tag": "b12780"}
        ),
        encoding="utf-8",
    )
    mgr_cpu = LlamaServerManager(
        paths, backend="cpu", model_profile="lite", gpu_layers=99
    )
    cmd, _env = mgr_cpu._resolve_command_and_env(18080)
    assert cmd[cmd.index("-ngl") + 1] == "0"

    # 2. Popen failure closes log handle
    opened_handles: list[Any] = []
    orig_open = Path.open

    def _spy_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        fh = orig_open(self, *args, **kwargs)
        if self == paths.llama_log_path:
            opened_handles.append(fh)
        return fh

    def _boom_popen(*_a: Any, **_kw: Any) -> Any:
        raise OSError("spawn failed")

    monkeypatch.setattr(Path, "open", _spy_open)
    monkeypatch.setattr(subprocess, "Popen", _boom_popen)
    with pytest.raises(OSError, match="spawn failed"):
        mgr_cpu.start()
    assert len(opened_handles) == 1
    assert opened_handles[0].closed is True
    assert mgr_cpu._log_fh is None
    monkeypatch.undo()

    # 3. Calling stop() during _wait_for_health aborts quickly (not 90s timeout)
    mgr_wait = LlamaServerManager(paths, startup_timeout_s=30.0, idle_timeout_s=10.0)
    dummy_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        start_new_session=(os.name != "nt"),
    )
    with mgr_wait._lock:
        mgr_wait._proc = dummy_proc
        mgr_wait._port = rt_mod.find_free_loopback_port()
        mgr_wait._stopping = False

    stopper = threading.Timer(0.15, mgr_wait.stop)
    stopper.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="stopped"):
            mgr_wait._wait_for_health(int(mgr_wait._port))  # type: ignore[arg-type]
    finally:
        stopper.cancel()
        mgr_wait.stop()
    assert (time.monotonic() - t0) < 3.0
    assert dummy_proc.poll() is not None

    # 4. Signal handler is signal-safe (sets _stopping without invoking stop())
    mgr_sig = LlamaServerManager(paths, idle_timeout_s=0)
    stop_called = False
    orig_stop = mgr_sig.stop

    def _spy_stop() -> None:
        nonlocal stop_called
        stop_called = True
        orig_stop()

    mgr_sig.stop = _spy_stop  # type: ignore[method-assign]
    orig_int = signal.getsignal(signal.SIGINT)
    try:
        mgr_sig._register_lifecycle_hooks()
        handler = signal.getsignal(signal.SIGINT)
        assert callable(handler)
        try:
            handler(signal.SIGINT, None)
        except KeyboardInterrupt:
            pass
        assert mgr_sig._stopping is True
        assert stop_called is False
    finally:
        orig_stop()
        signal.signal(signal.SIGINT, orig_int)

    # 5. Restart immediately after stop keeps watchdog alive
    mgr_restart = LlamaServerManager(paths, idle_timeout_s=1.5, startup_timeout_s=5.0)
    for _ in range(2):
        p = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            start_new_session=(os.name != "nt"),
        )
        with mgr_restart._lock:
            mgr_restart._proc = p
            mgr_restart._port = 19998
            mgr_restart._stopping = False
            mgr_restart._watchdog_stop.clear()
            mgr_restart._last_used = time.monotonic()
        mgr_restart._start_watchdog()
        assert (
            mgr_restart._watchdog_thread is not None
            and mgr_restart._watchdog_thread.is_alive()
        )
        mgr_restart.stop()
        assert p.poll() is not None


def test_load_frame_working_srgb_gray_preview_icc_and_positive_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD-044: 2D gray without proxy, sRGB preview fallback skips ICC, positive manual sliders apply."""
    import scansieve.ai.analyzer as az_mod
    from scansieve.imaging.pipeline import FrameRecipe
    import tifffile

    paths = get_app_paths(tmp_path / "vlm_prep")
    paths.ensure_dirs()
    gray_src = tmp_path / "gray.tif"
    tifffile.imwrite(
        gray_src,
        np.full((48, 64), 32000, dtype=np.uint16),
        photometric="minisblack",
        metadata=None,
    )

    base_row = {
        "id": 1,
        "proxy_rel_path": None,
        "abs_path_norm": str(gray_src),
        "preview_rel_path": None,
        "frame_index": 0,
        "crop_x": 0.0,
        "crop_y": 0.0,
        "crop_w": 1.0,
        "crop_h": 1.0,
        "deskew_deg": 0.0,
        "crop_confidence": 1.0,
        "is_bw": 1,
        "recipe_json": FrameRecipe(
            invert_negative=False, auto_levels=False, exposure_ev=1.5
        ).model_dump_json(),
        "icc_bytes": b"dummy-icc",
    }
    captured_icc: list[bytes | None] = []
    orig_to_srgb = az_mod.to_srgb_uint8

    def _spy_srgb(arr: np.ndarray, icc_bytes: bytes | None = None) -> Image.Image:
        captured_icc.append(icc_bytes)
        return orig_to_srgb(arr, None)

    monkeypatch.setattr(az_mod, "to_srgb_uint8", _spy_srgb)
    # 1. 2D grayscale source renders without crashing and applies manual exposure_ev
    img_pos = az_mod._load_frame_working_srgb(paths, base_row)
    assert img_pos.mode == "RGB"
    assert captured_icc[-1] == b"dummy-icc"
    # Exposure +1.5 EV must brighten mid-gray significantly over ~125
    assert np.asarray(img_pos).mean() > 180

    # 2. Missing proxy + missing source -> falls back to sRGB preview with icc_bytes=None
    prev_rel = "previews/fallback.jpg"
    prev_abs = paths.data_dir / prev_rel
    prev_abs.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), (120, 120, 120)).save(prev_abs, format="JPEG")
    prev_row = dict(base_row)
    prev_row["abs_path_norm"] = str(tmp_path / "missing.tif")
    prev_row["preview_rel_path"] = prev_rel
    prev_row["recipe_json"] = FrameRecipe(
        invert_negative=False, auto_levels=False, exposure_ev=0.0
    ).model_dump_json()
    img_fb = az_mod._load_frame_working_srgb(paths, prev_row)
    assert img_fb.mode == "RGB"
    assert captured_icc[-1] is None


def test_vlm_date_yy_dd_mm_urlerror_no_retry_log_cap_and_post_roll_recount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD-045: '98 14 07 parses as YY_DD_MM, 2-digit parsed_year expands, URLError doesn't retry, log rotates."""
    import urllib.error
    import scansieve.ai.analyzer as az_mod

    # 1. '98 14 07 -> 1998-07-14
    cands = az_mod.infer_date_candidates("'98 14 07")
    assert "YY_DD_MM" in cands
    assert cands["YY_DD_MM"].isoformat() == "1998-07-14"

    # 2. 2-digit parsed_year expands cleanly when resolving ambiguous candidate
    iso, ambig, _fmt = az_mod._resolve_single_frame_date(
        has_date_stamp=True,
        raw_date_text="07 04 '98",
        parsed_year=98,
        parsed_month=7,
        parsed_day=4,
        model_ambiguous=True,
    )
    assert iso == "1998-07-04"
    assert ambig is True

    # 3. Connection/URLError does not retry json_object
    calls = {"n": 0}

    def _fail_url(_req: Any, timeout: float = 10.0) -> Any:
        calls["n"] += 1
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(az_mod._VLM_OPENER, "open", _fail_url)
    ep = az_mod.VisionEndpointConfig(base_url="http://127.0.0.1:9/v1", model_name="m")
    with pytest.raises(RuntimeError, match="unreachable"):
        az_mod._post_chat_completion(
            ep,
            system_prompt="s",
            user_text="u",
            image_b64="AA==",
            schema_name="n",
            json_schema={"type": "object"},
        )
    assert calls["n"] == 1

    # 4. Log rotation triggers at >= 5 MiB
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    log_file = logs_dir / "ai_analysis.log"
    log_file.write_bytes(b"x" * az_mod._MAX_AI_LOG_BYTES)
    az_mod._append_ai_log(logs_dir, "fresh line\n")
    assert (logs_dir / "ai_analysis.log.1").is_file()
    assert log_file.read_text(encoding="utf-8") == "fresh line\n"


def test_aud046_multi_profile_switching_ignores_other_profile_recorded_size(
    tmp_path: Path,
) -> None:
    """AUD-046: Switching back to an earlier downloaded profile must not fail size check against installed.json."""
    from scansieve.ai.manifest import get_model_profile
    from scansieve.ai.runtime import get_installed_runtime_info

    paths = get_app_paths(tmp_path / "data")
    paths.ensure_dirs()
    bin_name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    bin_path = paths.runtime_bin_dir / bin_name
    bin_path.write_bytes(b"bin")

    prof_default = get_model_profile("default")
    prof_lite = get_model_profile("lite")
    (paths.runtime_models_dir / prof_default.model_file.filename).write_bytes(
        b"A" * 400
    )
    (paths.runtime_models_dir / prof_default.mmproj_file.filename).write_bytes(
        b"B" * 200
    )
    (paths.runtime_models_dir / prof_lite.model_file.filename).write_bytes(b"C" * 100)
    (paths.runtime_models_dir / prof_lite.mmproj_file.filename).write_bytes(b"D" * 50)

    # Simulate installed.json last written when downloading 'lite'
    (paths.runtime_dir / "installed.json").write_text(
        json.dumps(
            {
                "release_tag": "b12780",
                "backend": "cpu",
                "model_profile": "lite",
                "model_size_bytes": 100,
                "mmproj_size_bytes": 50,
            }
        ),
        encoding="utf-8",
    )

    info_default = get_installed_runtime_info(paths, profile_id="default")
    assert info_default.installed is True
    assert info_default.model_installed is True

    # Matching profile still enforces recorded size (detects truncation)
    (paths.runtime_models_dir / prof_lite.model_file.filename).write_bytes(b"C" * 10)
    info_lite = get_installed_runtime_info(paths, profile_id="lite")
    assert info_lite.model_installed is False


def test_aud050_terminate_timeout_redirect_reason_and_manual_date_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD-050: _terminate_process_group handles TimeoutExpired, empty redirect keeps reason, manual date skips ambiguous_date."""
    import subprocess
    import urllib.error
    import scansieve.ai.analyzer as az_mod
    from scansieve.ai.runtime import LlamaServerManager

    # 1. _terminate_process_group does not leak TimeoutExpired on second wait
    class _StubbornProc:
        pid = 99999

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            raise subprocess.TimeoutExpired(cmd="llama-server", timeout=timeout or 1.0)

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, b"", b""),
    )
    LlamaServerManager._terminate_process_group(_StubbornProc())  # type: ignore[arg-type]

    # 2. Empty-body HTTPError falls back to http_err.reason (e.g. blocked redirect)
    def _raise_redirect(_req: Any, timeout: float = 10.0) -> Any:
        raise urllib.error.HTTPError(
            "https://example.com/v1/chat/completions",
            302,
            "Blocked HTTPS-to-HTTP redirect downgrade",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b""),
        )

    monkeypatch.setattr(az_mod._VLM_OPENER, "open", _raise_redirect)
    ep = az_mod.VisionEndpointConfig(base_url="https://example.com/v1", model_name="m")
    with pytest.raises(RuntimeError, match="Blocked HTTPS-to-HTTP redirect downgrade"):
        az_mod._post_chat_completion(
            ep,
            system_prompt="s",
            user_text="u",
            image_b64="AA==",
            schema_name="n",
            json_schema={"type": "object"},
        )

    # 3. Manual date_source does not add REVIEW_REASON_AMBIGUOUS_DATE
    from scansieve.ai.analyzer import REVIEW_REASON_AMBIGUOUS_DATE, analyze_single_frame

    dummy_img = Image.new("RGB", (64, 64), (120, 120, 120))
    monkeypatch.setattr(
        az_mod, "_load_frame_working_srgb", lambda *_a, **_kw: dummy_img
    )
    monkeypatch.setattr(
        az_mod,
        "_post_chat_completion",
        lambda *_a, **_kw: {
            "rotation_deg": 0,
            "rotation_confidence": 0.95,
            "has_date_stamp": True,
            "raw_date_text": "07 04 '98",
            "date_ambiguous": True,
            "date_confidence": 0.4,
            "is_blank_or_corrupt": False,
        },
    )
    fake_row = {
        "id": 1,
        "rotation_deg": 0,
        "date_source": "manual",
        "review_reasons_json": "[]",
    }
    payload, _zoom = analyze_single_frame(
        get_app_paths(tmp_path / "d2"),
        fake_row,
        ep,
        confidence_threshold=0.75,
        corner_zoom=False,
        verify_orientation=False,
    )
    assert REVIEW_REASON_AMBIGUOUS_DATE not in payload["review_reasons"]
    assert payload["needs_review"] is False
