"""Loopback-only Python standard-library ThreadingHTTPServer for ScanSieve."""

from __future__ import annotations

import json
import mimetypes
import os
import re
import socketserver
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from scansieve.config import (
    AppPaths,
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
    get_app_paths,
)
from scansieve.db.repository import CatalogRepository
from scansieve.web.cache import ProxyMemoryCache
from scansieve.web.jobs import BackgroundJobRunner
from scansieve.web.routes.api import ApiResponse, ApiRouter

STATIC_DIR = Path(__file__).resolve().parent / "static"

_HOST_PORT_RE = re.compile(r"^(\[[0-9a-fA-F:]+\]|[a-zA-Z0-9.-]+)(?::\d{1,5})?$")
_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]"})

_EXTRA_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


def is_valid_loopback_host(host_header: str | None) -> bool:
    """Validate HTTP Host header strictly against loopback hostnames."""
    if not host_header:
        return False
    candidate = host_header.strip()
    match = _HOST_PORT_RE.match(candidate)
    if not match:
        return False
    hostname = match.group(1).lower()
    if hostname not in _ALLOWED_LOOPBACK_HOSTS:
        return False
    if ":" in candidate and not candidate.endswith("]"):
        # Verify port segment is numeric 1..65535
        port_part = candidate.rsplit(":", 1)[-1]
        if not port_part.isdigit():
            return False
        port_num = int(port_part)
        if port_num < 1 or port_num > 65535:
            return False
    return True


def is_valid_loopback_origin(origin_header: str | None, expected_port: int) -> bool:
    """Validate HTTP Origin header strictly against loopback HTTP + bound port."""
    if not origin_header:
        return False
    candidate = origin_header.strip()
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return False
    if parsed.scheme.lower() != "http":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    hostname = (parsed.hostname or "").lower()
    if hostname not in ("127.0.0.1", "localhost", "::1"):
        return False
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is None:
        port = 80
    return port == expected_port


class _RequestBodyError(Exception):
    """HTTP request body framing/size error requiring connection close."""

    def __init__(self, message: str, status: HTTPStatus) -> None:
        super().__init__(message)
        self.status = status


class ScanSieveHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound strictly to 127.0.0.1 with shared catalog & caches."""

    daemon_threads = True
    allow_reuse_address = os.name != "nt"

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        paths: AppPaths,
        static_dir: Path = STATIC_DIR,
        no_ai: bool = False,
    ) -> None:
        if server_address[0] != DEFAULT_SERVER_HOST:
            raise ValueError(
                f"ScanSieve server must bind strictly to {DEFAULT_SERVER_HOST}"
            )
        paths.ensure_dirs()
        self.paths = paths
        self.no_ai = no_ai
        self.repo = CatalogRepository(paths.db_path)
        self.proxy_cache = ProxyMemoryCache(max_entries=10)
        self.job_runner = BackgroundJobRunner(paths, self.repo, no_ai=no_ai)
        self.static_dir = static_dir.resolve()
        self.api_router = ApiRouter(
            paths=self.paths,
            repo=self.repo,
            proxy_cache=self.proxy_cache,
            job_runner=self.job_runner,
            no_ai=no_ai,
        )
        super().__init__(server_address, ScanSieveRequestHandler)

    def server_bind(self) -> None:
        # Bypass HTTPServer's blocking socket.getfqdn() reverse-DNS lookup on 127.0.0.1 (slow on macOS).
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)

    def server_close(self) -> None:
        try:
            self.job_runner.shutdown()
        finally:
            self.proxy_cache.clear()
            super().server_close()


class ScanSieveRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler enforcing loopback Host validation and serving API + static UI."""

    protocol_version = "HTTP/1.1"
    timeout = 30
    server: ScanSieveHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request stderr spam; errors still go through handle_error if needed.
        return

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        *,
        cache_control: str = "no-store",
        send_body: bool = True,
        close_connection: bool = False,
    ) -> None:
        try:
            if close_connection:
                self.close_connection = True
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
                "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            )
            if close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            if send_body and body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return

    def _send_api_response(
        self,
        resp: ApiResponse,
        *,
        send_body: bool = True,
        close_connection: bool = False,
    ) -> None:
        self._send_bytes(
            resp.status,
            resp.content_type,
            resp.body,
            cache_control=resp.cache_control,
            send_body=send_body,
            close_connection=close_connection,
        )

    def _has_request_body_headers(self) -> bool:
        if self.headers.get("Transfer-Encoding") is not None:
            return True
        cl_values = self.headers.get_all("Content-Length") or []
        if len(cl_values) > 1:
            return True
        raw_len = (cl_values[0] if cl_values else "").strip()
        return bool(raw_len and raw_len != "0")

    def _check_host(self, *, close_on_error: bool = False) -> bool:
        if is_valid_loopback_host(self.headers.get("Host")):
            return True
        payload = json.dumps({"error": "Forbidden: non-loopback Host header"}).encode(
            "utf-8"
        )
        self._send_bytes(
            HTTPStatus.FORBIDDEN,
            "application/json; charset=utf-8",
            payload,
            close_connection=close_on_error,
        )
        return False

    def _check_csrf(self, method: str) -> bool:
        """Enforce Origin, Sec-Fetch-Site, and Content-Type on state-changing API calls."""
        if method not in ("POST", "PATCH", "DELETE"):
            return True
        close_err = self._has_request_body_headers()

        origin = self.headers.get("Origin")
        if origin is not None and not is_valid_loopback_origin(
            origin, self.server.server_port
        ):
            payload = json.dumps(
                {"error": "Forbidden: cross-origin request rejected"}
            ).encode("utf-8")
            self._send_bytes(
                HTTPStatus.FORBIDDEN,
                "application/json; charset=utf-8",
                payload,
                close_connection=close_err,
            )
            return False

        sec_fetch_site = self.headers.get("Sec-Fetch-Site")
        if sec_fetch_site is not None:
            if sec_fetch_site.strip().lower() not in ("same-origin", "none"):
                payload = json.dumps(
                    {"error": "Forbidden: cross-site Sec-Fetch-Site header rejected"}
                ).encode("utf-8")
                self._send_bytes(
                    HTTPStatus.FORBIDDEN,
                    "application/json; charset=utf-8",
                    payload,
                    close_connection=close_err,
                )
                return False

        require_json_ct = method in ("POST", "PATCH")
        if method == "DELETE" and self._has_request_body_headers():
            require_json_ct = True
        if require_json_ct:
            ct = (
                (self.headers.get("Content-Type") or "")
                .split(";", 1)[0]
                .strip()
                .lower()
            )
            if ct != "application/json":
                payload = json.dumps(
                    {
                        "error": "Unsupported Media Type: Content-Type must be application/json"
                    }
                ).encode("utf-8")
                self._send_bytes(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    "application/json; charset=utf-8",
                    payload,
                    close_connection=close_err,
                )
                return False
        return True

    def _read_request_body(self) -> bytes:
        if self.headers.get("Transfer-Encoding") is not None:
            raise _RequestBodyError(
                "Transfer-Encoding is not supported",
                HTTPStatus.NOT_IMPLEMENTED,
            )
        cl_values = self.headers.get_all("Content-Length") or []
        if len(cl_values) > 1:
            raise _RequestBodyError(
                "Duplicate Content-Length headers are not allowed",
                HTTPStatus.BAD_REQUEST,
            )
        raw_len = cl_values[0] if cl_values else None
        if raw_len is None or not raw_len.strip():
            return b""
        clean_len = raw_len.strip()
        if not re.fullmatch(r"[0-9]+", clean_len):
            raise _RequestBodyError(
                "Invalid Content-Length header", HTTPStatus.BAD_REQUEST
            )
        length = int(clean_len)
        if length == 0:
            return b""
        # Guard against unreasonable payloads (> 8 MiB JSON)
        if length > 8 * 1024 * 1024:
            raise _RequestBodyError(
                "Request payload too large", HTTPStatus.REQUEST_ENTITY_TOO_LARGE
            )
        data = self.rfile.read(length)
        if len(data) != length:
            raise _RequestBodyError("Incomplete request body", HTTPStatus.BAD_REQUEST)
        return data

    def _serve_static(self, req_path: str, *, send_body: bool = True) -> None:
        close_unread = self._has_request_body_headers()
        rel = "index.html" if req_path in ("", "/") else req_path.lstrip("/")
        if not rel or rel.endswith("/"):
            rel = "index.html"

        try:
            target = (self.server.static_dir / rel).resolve()
        except OSError:
            self._send_bytes(
                HTTPStatus.NOT_FOUND,
                "text/plain; charset=utf-8",
                b"Not found",
                send_body=send_body,
                close_connection=close_unread,
            )
            return

        if not target.is_relative_to(self.server.static_dir) or not target.is_file():
            self._send_bytes(
                HTTPStatus.NOT_FOUND,
                "text/plain; charset=utf-8",
                b"Not found",
                send_body=send_body,
                close_connection=close_unread,
            )
            return

        suffix = target.suffix.lower()
        content_type = _EXTRA_MIME_TYPES.get(suffix)
        if content_type is None:
            guessed, _ = mimetypes.guess_type(str(target))
            content_type = guessed or "application/octet-stream"

        data = target.read_bytes()
        cache_ctrl = (
            "no-cache" if suffix in (".html", ".js", ".css") else "public, max-age=3600"
        )
        self._send_bytes(
            HTTPStatus.OK,
            content_type,
            data,
            cache_control=cache_ctrl,
            send_body=send_body,
            close_connection=close_unread,
        )

    def _handle_request(self, method: str, *, send_body: bool = True) -> None:
        if not self._check_host(close_on_error=self._has_request_body_headers()):
            return

        parsed = urlsplit(self.path)
        req_path = parsed.path

        if req_path.startswith("/api/"):
            if not self._check_csrf(method):
                return
            body_read = method in ("POST", "PATCH", "PUT")
            try:
                raw_body = self._read_request_body() if body_read else b""
            except _RequestBodyError as exc:
                payload = json.dumps({"error": str(exc)}).encode("utf-8")
                self._send_bytes(
                    exc.status,
                    "application/json; charset=utf-8",
                    payload,
                    send_body=send_body,
                    close_connection=True,
                )
                return

            api_method = "GET" if method == "HEAD" else method
            resp = self.server.api_router.dispatch(
                api_method, req_path, parsed.query, raw_body
            )
            close_unread = (not body_read) and self._has_request_body_headers()
            self._send_api_response(
                resp, send_body=send_body, close_connection=close_unread
            )
            return

        if method in ("GET", "HEAD"):
            self._serve_static(req_path, send_body=send_body)
            return

        payload = json.dumps({"error": "Method not allowed"}).encode("utf-8")
        self._send_bytes(
            HTTPStatus.METHOD_NOT_ALLOWED,
            "application/json; charset=utf-8",
            payload,
            close_connection=self._has_request_body_headers(),
        )

    def do_GET(self) -> None:
        self._handle_request("GET", send_body=True)

    def do_HEAD(self) -> None:
        self._handle_request("HEAD", send_body=False)

    def do_POST(self) -> None:
        self._handle_request("POST", send_body=True)

    def do_PATCH(self) -> None:
        self._handle_request("PATCH", send_body=True)

    def do_DELETE(self) -> None:
        self._handle_request("DELETE", send_body=True)


def create_server(
    *,
    port: int = DEFAULT_SERVER_PORT,
    data_dir: Path | str | None = None,
    paths: AppPaths | None = None,
    no_ai: bool = False,
) -> ScanSieveHTTPServer:
    """Create a loopback ScanSieveHTTPServer bound strictly to 127.0.0.1."""
    resolved_paths = paths or get_app_paths(data_dir)
    return ScanSieveHTTPServer(
        (DEFAULT_SERVER_HOST, port), paths=resolved_paths, no_ai=no_ai
    )


def run_server(
    *,
    port: int = DEFAULT_SERVER_PORT,
    data_dir: Path | str | None = None,
    open_browser: bool = False,
    no_ai: bool = False,
) -> None:
    """Start the loopback HTTP server until interrupted."""
    server = create_server(port=port, data_dir=data_dir, no_ai=no_ai)
    actual_port = server.server_address[1]
    url = f"http://{DEFAULT_SERVER_HOST}:{actual_port}/"

    if open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
