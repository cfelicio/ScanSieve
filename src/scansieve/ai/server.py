"""Managed local llama-server process supervisor bound strictly to 127.0.0.1."""

from __future__ import annotations

import atexit
import http.client
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scansieve.ai.manifest import detect_hardware_capabilities, get_model_profile
from scansieve.config import AppPaths


@dataclass(frozen=True, slots=True)
class VisionEndpointConfig:
    """Resolved OpenAI-compatible vision endpoint target."""

    base_url: str
    model_name: str
    api_key: str | None = None
    timeout_s: float = 120.0
    is_managed: bool = True


def find_free_loopback_port() -> int:
    """Bind an ephemeral port on 127.0.0.1 and return it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tail_log(log_path: Path, max_lines: int = 25) -> str:
    if not log_path.is_file():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError:
        return ""


class LlamaServerManager:
    """Lifecycle supervisor for managed local llama-server bound strictly to 127.0.0.1."""

    def __init__(
        self,
        paths: AppPaths,
        *,
        backend: str = "auto",
        model_profile: str = "default",
        gpu_layers: int = 99,
        ctx_size: int = 4096,
        parallel_slots: int = 1,
        idle_timeout_s: float = 120.0,
        startup_timeout_s: float = 90.0,
    ) -> None:
        self.paths = paths
        self.backend = backend
        self.model_profile = model_profile
        self.gpu_layers = gpu_layers
        self.ctx_size = ctx_size
        self.parallel_slots = parallel_slots
        self.idle_timeout_s = idle_timeout_s
        self.startup_timeout_s = startup_timeout_s

        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._terminating_proc: subprocess.Popen[bytes] | None = None
        self._log_fh: Any = None
        self._port: int | None = None
        self._last_used: float = 0.0
        self._in_flight: int = 0
        self._stopping: bool = False
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._atexit_registered = False
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None
        self._signals_installed = False

    @property
    def port(self) -> int | None:
        with self._lock:
            return self._port

    @property
    def is_running(self) -> bool:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            return (
                self._terminating_proc is not None
                and self._terminating_proc.poll() is None
            )

    @property
    def base_url(self) -> str:
        with self._lock:
            if self._port is None:
                raise RuntimeError("llama-server is not running")
            return f"http://127.0.0.1:{self._port}/v1"

    def touch(self) -> None:
        """Reset idle watchdog timestamp when a request starts or completes."""
        with self._lock:
            self._last_used = time.monotonic()

    @contextmanager
    def track_request(self) -> Any:
        """Keep the idle watchdog from killing llama-server while a request is in flight."""
        with self._lock:
            self._in_flight += 1
            self._last_used = time.monotonic()
        try:
            yield
        finally:
            with self._lock:
                self._in_flight = max(0, self._in_flight - 1)
                self._last_used = time.monotonic()

    def build_endpoint_config(
        self, *, timeout_s: float = 120.0
    ) -> VisionEndpointConfig:
        """Ensure server is running and return OpenAI-compatible VisionEndpointConfig."""
        self.start()
        self.touch()
        profile = get_model_profile(self.model_profile)
        return VisionEndpointConfig(
            base_url=self.base_url,
            model_name=profile.model_file.filename,
            api_key=None,
            timeout_s=timeout_s,
            is_managed=True,
        )

    def _resolve_command_and_env(self, port: int) -> tuple[list[str], dict[str, str]]:
        from scansieve.ai.runtime import get_installed_runtime_info

        info = get_installed_runtime_info(self.paths, profile_id=self.model_profile)
        if not info.binary_installed or not info.binary_path:
            raise FileNotFoundError(
                "Managed llama-server binary is not installed. Run 'scansieve ai download' first."
            )
        if not info.model_installed or not info.model_path or not info.mmproj_path:
            raise FileNotFoundError(
                f"VLM model profile '{self.model_profile}' is not downloaded. Run 'scansieve ai download --model {self.model_profile}'."
            )

        explicit_backend = self.backend.strip().lower()
        resolved_backend = (
            (info.backend or "auto").lower()
            if explicit_backend == "auto"
            else explicit_backend
        )
        if resolved_backend == "auto":
            resolved_backend = detect_hardware_capabilities().recommended_backend
        ngl = 0 if resolved_backend == "cpu" else int(self.gpu_layers)

        cmd = [
            info.binary_path,
            "-m",
            info.model_path,
            "--mmproj",
            info.mmproj_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(self.ctx_size),
            "-np",
            str(self.parallel_slots),
            "-ngl",
            str(ngl),
            "--image-min-tokens",
            "1024",
            "--image-max-tokens",
            "2048",
        ]

        env = os.environ.copy()
        bin_dir = str(Path(info.binary_path).parent)
        if sys.platform == "win32":
            env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        elif sys.platform == "darwin":
            env["DYLD_LIBRARY_PATH"] = (
                bin_dir + os.pathsep + env.get("DYLD_LIBRARY_PATH", "")
            )
        else:
            env["LD_LIBRARY_PATH"] = (
                bin_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
            )
        return cmd, env

    def start(self) -> int:
        """Start llama-server if not already running and wait until /health returns 200."""
        prev_watchdog: threading.Thread | None = None
        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._port is not None
            ):
                self._last_used = time.monotonic()
                return self._port
            if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
                prev_watchdog = self._watchdog_thread
                self._watchdog_stop.set()

        if (
            prev_watchdog is not None
            and prev_watchdog is not threading.current_thread()
        ):
            prev_watchdog.join(timeout=2.0)

        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._port is not None
            ):
                self._last_used = time.monotonic()
                return self._port
            self._stopping = False
            self._watchdog_stop.clear()
            self.paths.ensure_dirs()
            port = find_free_loopback_port()
            cmd, env = self._resolve_command_and_env(port)

            log_path = self.paths.llama_log_path
            log_fh = log_path.open("ab")
            try:
                header = f"\n=== Starting llama-server on 127.0.0.1:{port} ({datetime.now(UTC).isoformat()}) ===\n"
                log_fh.write(header.encode("utf-8"))
                log_fh.flush()

                popen_kwargs: dict[str, Any] = {
                    "stdin": subprocess.DEVNULL,
                    "stdout": log_fh,
                    "stderr": subprocess.STDOUT,
                    "env": env,
                }
                if sys.platform == "win32":
                    popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                else:
                    popen_kwargs["start_new_session"] = True

                proc = subprocess.Popen(cmd, **popen_kwargs)
            except Exception:
                try:
                    log_fh.close()
                except OSError:
                    pass
                raise

            self._log_fh = log_fh
            self._proc = proc
            self._port = port
            self._last_used = time.monotonic()
            self._register_lifecycle_hooks()

        try:
            self._wait_for_health(port)
        except Exception:
            self.stop()
            raise

        self._start_watchdog()
        return port

    def _wait_for_health(self, port: int) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        last_err: str | None = None
        while time.monotonic() < deadline:
            with self._lock:
                stopping = self._stopping
                proc = self._proc
            if stopping or proc is None:
                raise RuntimeError("llama-server startup stopped")
            if proc.poll() is not None:
                tail = _tail_log(self.paths.llama_log_path)
                raise RuntimeError(
                    f"llama-server exited prematurely (code={proc.returncode}). Log tail:\n{tail}"
                )
            conn: http.client.HTTPConnection | None = None
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                resp.read()
                if resp.status == 200:
                    return
                last_err = f"HTTP {resp.status}"
            except (http.client.HTTPException, TimeoutError, OSError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            finally:
                if conn is not None:
                    conn.close()
            time.sleep(0.25)

        tail = _tail_log(self.paths.llama_log_path)
        raise TimeoutError(
            f"llama-server did not become healthy within {self.startup_timeout_s:.1f}s "
            f"(last check: {last_err or 'unknown'}). Log tail:\n{tail}"
        )

    def _start_watchdog(self) -> None:
        if self.idle_timeout_s <= 0:
            return
        with self._lock:
            self._watchdog_stop.clear()
            if self._watchdog_thread is not None and self._watchdog_thread.is_alive():
                return

            def _watch() -> None:
                poll_s = min(5.0, max(0.25, self.idle_timeout_s / 4.0))
                while not self._watchdog_stop.wait(poll_s):
                    with self._lock:
                        if self._proc is None or self._proc.poll() is not None:
                            return
                        if self._in_flight > 0:
                            should_stop = False
                        else:
                            idle_for = time.monotonic() - self._last_used
                            should_stop = idle_for >= self.idle_timeout_s
                    if should_stop:
                        self.stop()
                        return

            self._watchdog_thread = threading.Thread(
                target=_watch,
                name="scansieve-llama-watchdog",
                daemon=True,
            )
            self._watchdog_thread.start()

    def _register_lifecycle_hooks(self) -> None:
        if not self._atexit_registered:
            atexit.register(self.stop)
            self._atexit_registered = True

        if (
            not self._signals_installed
            and threading.current_thread() is threading.main_thread()
        ):
            self_ref = weakref.ref(self)
            prev_sigint = signal.getsignal(signal.SIGINT)
            prev_sigterm = (
                signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
            )

            def _handle_sig(signum: int, frame: Any) -> None:
                mgr = self_ref()
                if mgr is not None:
                    mgr._stopping = True
                prev = prev_sigint if signum == signal.SIGINT else prev_sigterm
                if callable(prev):
                    prev(signum, frame)
                elif prev == signal.SIG_DFL:
                    raise (
                        KeyboardInterrupt
                        if signum == signal.SIGINT
                        else SystemExit(128 + signum)
                    )

            self._prev_sigint = prev_sigint
            signal.signal(signal.SIGINT, _handle_sig)
            if hasattr(signal, "SIGTERM"):
                self._prev_sigterm = prev_sigterm
                signal.signal(signal.SIGTERM, _handle_sig)
            self._signals_installed = True

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
        try:
            if proc.poll() is not None:
                return
            if os.name != "nt":
                try:
                    pgid = os.getpgid(proc.pid)
                    if pgid != os.getpgrp():
                        os.killpg(pgid, signal.SIGTERM)
                    else:
                        proc.terminate()
                except (ProcessLookupError, PermissionError, OSError):
                    proc.terminate()
            else:
                proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    try:
                        pgid = os.getpgid(proc.pid)
                        if pgid != os.getpgrp():
                            os.killpg(pgid, signal.SIGKILL)
                        else:
                            proc.kill()
                    except (ProcessLookupError, PermissionError, OSError):
                        proc.kill()
                else:
                    taskkill_bin = shutil.which("taskkill")
                    if taskkill_bin:
                        try:
                            subprocess.run(
                                [taskkill_bin, "/F", "/T", "/PID", str(proc.pid)],
                                capture_output=True,
                                timeout=3.0,
                                check=False,
                            )
                        except (OSError, subprocess.SubprocessError):
                            proc.kill()
                    if proc.poll() is None:
                        proc.kill()
                proc.wait(timeout=3.0)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def stop(self) -> None:
        """Terminate llama-server cleanly and release GPU VRAM."""
        self._watchdog_stop.set()
        with self._lock:
            self._stopping = True
            proc = self._proc
            self._proc = None
            self._port = None
            if proc is not None:
                self._terminating_proc = proc
            log_fh = self._log_fh
            self._log_fh = None
            watchdog = self._watchdog_thread
            self._watchdog_thread = None
            if self._atexit_registered:
                atexit.unregister(self.stop)
                self._atexit_registered = False

        try:
            if proc is not None:
                self._terminate_process_group(proc)
        finally:
            if proc is not None:
                with self._lock:
                    if self._terminating_proc is proc:
                        self._terminating_proc = None

        if log_fh is not None:
            try:
                log_fh.flush()
                log_fh.close()
            except OSError:
                pass

        if watchdog is not None and watchdog is not threading.current_thread():
            watchdog.join(timeout=2.0)

        if (
            self._signals_installed
            and threading.current_thread() is threading.main_thread()
        ):
            try:
                if self._prev_sigint is not None:
                    signal.signal(signal.SIGINT, self._prev_sigint)
                if hasattr(signal, "SIGTERM") and self._prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, self._prev_sigterm)
            except (ValueError, OSError):
                pass
            self._signals_installed = False

    def __enter__(self) -> LlamaServerManager:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
