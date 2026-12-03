"""The page and its API (stdlib http.server, brick-observe's metrics and spans).

    GET /                          the page (static/index.html)
    GET /api/latest                the newest processed frame and its detections
    GET /api/frames?label=&before=&limit=
                                   processed frames, newest first, labels counted
    GET /api/frame/<id>            one frame and its detections
                                   (each frame also has `sighted`: the classes
                                   sighted in the snapshot interval up to it)
    GET /api/labels?hours=24       each label seen: in how many frames, when last
                                   (detected, or sighted in the interval up to it)
    GET /api/sightings?label=&before=&limit=&rejected=
                                   moving things the verifier named (or, with
                                   rejected=1, the ones it didn't), newest first
    GET /api/sighting/<id>         one sighting
    GET /api/sighted?hours=24      each class sighted: how many times, when last
    GET /img/<date>/<file>.jpg     a stored image
    GET /metrics, /health
"""

from __future__ import annotations

import json
import math
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import parse_qs, urlsplit

import brick_observe
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .store import Store

PAGE = files("lidless_watch").joinpath("static/index.html").read_bytes()
MAX_LIMIT = 500
# Routes with a part that varies, as brick-observe labels them (bounded series).
ROUTE_PREFIXES = {
    "/api/frame/": "/api/frame/<id>",
    "/api/sighting/": "/api/sighting/<id>",
    "/img/": "/img/<path>",
}


def number(value: str | None, default: float, low: float, high: float) -> float:
    """A query parameter as a number within [low, high]; default if missing or not a finite number."""
    try:
        got = float(value) if value is not None else default
    except ValueError:
        return default
    return min(max(got, low), high) if math.isfinite(got) else default


def make_server(store: Store, host: str, port: int, window: float = 60) -> ThreadingHTTPServer:
    """The page's server; window: the snapshot interval, the seconds of sightings each frame carries."""
    class Handler(brick_observe.httpserver.Observed, BaseHTTPRequestHandler):
        routes = {"/", "/api/latest", "/api/frames", "/api/labels", "/api/sightings", "/api/sighted"}

        def _brick_observe_route(self) -> str:
            path = urlsplit(self.path).path
            for prefix, route in ROUTE_PREFIXES.items():
                if path.startswith(prefix):
                    return route
            return super()._brick_observe_route()

        def log_message(self, fmt: str, *args: object) -> None:
            pass  # brick-observe logs each request

        def _send(self, code: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value: Any, code: int = 200) -> None:
            self._send(code, json.dumps(value).encode(), "application/json")

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            path = url.path
            if path == "/health":
                self._send(200, b"ok", "text/plain")
            elif path == "/metrics":
                self._send(200, generate_latest(), CONTENT_TYPE_LATEST)
            elif path == "/":
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif path == "/api/latest":
                self._json(store.latest(window))
            elif path == "/api/frames":
                limit = int(number(q.get("limit"), 60, 1, MAX_LIMIT))
                before = number(q.get("before"), 0, 0, 1e12) or None
                self._json(store.frames(limit, before, q.get("label") or None, window))
            elif path == "/api/labels":
                hours = number(q.get("hours"), 24, 1, 24 * 90)
                self._json(store.labels(time.time() - hours * 3600, window))
            elif path == "/api/sightings":
                limit = int(number(q.get("limit"), 60, 1, MAX_LIMIT))
                before = number(q.get("before"), 0, 0, 1e12) or None
                self._json(store.sightings(limit, before, q.get("label") or None,
                                           accepted=q.get("rejected") != "1"))
            elif path == "/api/sighted":
                hours = number(q.get("hours"), 24, 1, 24 * 90)
                self._json(store.sighting_labels(time.time() - hours * 3600))
            elif m := re.fullmatch(r"/api/sighting/(\d+)", path):
                found = store.sighting(int(m[1]))
                self._json(found, 200 if found else 404)
            elif m := re.fullmatch(r"/api/frame/(\d+)", path):
                found = store.frame(int(m[1]), window)
                self._json(found, 200 if found else 404)
            elif path.startswith("/img/") and (img := store.path(path.removeprefix("/img/"))) is not None:
                self._send(200, img.read_bytes(), "image/jpeg", "max-age=86400, immutable")
            else:
                self._send(404, b"not found", "text/plain")

    return ThreadingHTTPServer((host, port), Handler)
