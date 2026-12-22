"""A local, read-only inspector: one HTML page and a JSON API over Postgres and Neo4j.

Standard library only (decisions.md, 2026-12-22). It binds to 127.0.0.1 and is single-threaded, so
one Postgres connection is enough. It is a debugging view of the pipeline, not the Phase 4 web app.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from lacuna.ui import queries

log = logging.getLogger("lacuna.ui")
STATIC = Path(__file__).with_name("static")


def _json_default(o):
    if isinstance(o, datetime | date):
        return o.isoformat()
    if isinstance(o, Decimal):
        return float(o)
    return str(o)


def route(path: str, params: dict[str, str], conn, repo) -> tuple[int, object]:
    """Map an API path to (status, payload). Kept free of HTTP details so it is unit-testable."""
    q = params.get
    if path == "/api/overview":
        return 200, queries.overview(conn, repo)
    if path == "/api/topics":
        return 200, queries.topics(conn)
    if path == "/api/topic":
        t = queries.topic(conn, repo, q("id", ""))
        return (200, t) if t else (404, {"error": "unknown topic"})
    if path == "/api/paper":
        p = queries.paper(conn, repo, q("id", ""))
        return (200, p) if p else (404, {"error": "unknown paper"})
    if path == "/api/search":
        text = (q("q") or "").strip()
        if not text:
            return 400, {"error": "empty query"}
        k = int(q("k") or 10) if (q("k") or "10").isdigit() else 10
        return 200, queries.search(conn, q("topic"), text, k)
    if path == "/api/graph":
        return 200, queries.graph(conn, repo, q("topic", ""))
    if path == "/api/evals":
        return 200, queries.eval_files()
    if path == "/api/eval":
        body = queries.eval_file(q("name", ""))
        return (
            (200, {"name": q("name"), "markdown": body})
            if body is not None
            else (404, {"error": "not found"})
        )
    return 404, {"error": f"no route {path}"}


def make_handler(conn, repo):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: one line per request at debug level
            log.debug(fmt, *args)

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - stdlib name
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if not url.path.startswith("/api/"):
                return self._send(404, b"not found", "text/plain")
            params = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                status, payload = route(url.path, params, conn, repo)
            except Exception as e:  # noqa: BLE001 - show the error in the page, keep serving
                log.exception("request failed: %s", self.path)
                status, payload = 500, {"error": f"{type(e).__name__}: {e}"[:300]}
            self._send(status, json.dumps(payload, default=_json_default).encode(), "application/json")

    return Handler


def serve(port: int = 8765) -> None:
    from lacuna.db import connect, migrate

    conn = connect()
    migrate(conn)
    repo = None
    try:
        from lacuna.graph.repo import GraphRepo

        repo = GraphRepo.from_settings()
        repo.driver.verify_connectivity()
    except Exception as e:  # noqa: BLE001 - Postgres views still work without the graph
        log.warning("Neo4j unavailable, graph views will be empty: %s", e)
        repo = None
    httpd = HTTPServer(("127.0.0.1", port), make_handler(conn, repo))
    print(f"Lacuna inspector on http://127.0.0.1:{port}  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        conn.close()
        if repo is not None:
            repo.close()
