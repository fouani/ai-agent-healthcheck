"""Shared mock HTTP server for provider adapter tests.

Runs a disposable local HTTP server on a free port. Tests can configure
responses per path/method: status, body, headers, and delay.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional


class MockHandler(BaseHTTPRequestHandler):
    """Handler driven by a shared route table."""

    route_table: dict[str, dict] = {}
    call_log: list[dict] = []

    def log_message(self, fmt, *args):  # silence default stderr logging
        return

    def _read_body(self) -> Optional[bytes]:
        length = int(self.headers.get("Content-Length", 0) or 0)
        if length:
            return self.rfile.read(length)
        return None

    def _dispatch(self, method: str) -> None:
        path = self.path.split("?", 1)[0]
        body = self._read_body()
        self.call_log.append({
            "method": method,
            "path": path,
            "headers": dict(self.headers),
            "body": body.decode("utf-8", errors="replace") if body else None,
        })
        route = self.route_table.get(path)
        if route is None:
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"not found"}')
            return
        status = route.get("status", 200)
        response_body = route.get("body", {})
        if isinstance(response_body, (dict, list)):
            response_body = json.dumps(response_body).encode("utf-8")
        elif isinstance(response_body, str):
            response_body = response_body.encode("utf-8")
        elif response_body is None:
            response_body = b""
        delay = route.get("delay", 0)
        if delay:
            import time
            time.sleep(delay)
        self.send_response(status)
        for key, value in route.get("headers", {}).items():
            self.send_header(key, value)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        try:
            self.wfile.write(response_body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # Expected when the client deliberately times out.

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")


class MockServer:
    """Context-managed disposable mock HTTP server."""

    def __init__(self) -> None:
        self._handler = type("IsolatedMockHandler", (MockHandler,), {"route_table": {}, "call_log": []})
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"

    def set_route(self, path: str, config: dict) -> None:
        self._handler.route_table[path] = config

    def clear_routes(self) -> None:
        self._handler.route_table = {}

    def call_log(self) -> list[dict]:
        return list(self._handler.call_log)

    def shutdown(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.shutdown()
