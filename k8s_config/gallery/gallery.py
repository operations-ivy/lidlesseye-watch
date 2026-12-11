"""The photographer's gallery: lidlesseye.brick.nozdormu.cloud.

It shows every sunrise and sunset window the collector kept, a bracket a
minute (DATA/raw/<date>/<kind>/<HHMM>/), and takes a thumbs up or down and a
note on any image (the user, 2026-12-11). Nothing acts on the feedback: it is
kept in SQLite (FEEDBACK, a local-path volume, not backed up) to train and
tune future images by.

"Go live" plays the camera's own HLS stream through this server, except during
a window (the collector's, from DATA/sun.json, a minute either side) or while
the shutter holds the camera: then the stream is refused (the user,
2026-12-10).

Standard library only, on the stock Python image (this file is a ConfigMap,
beside the collector's, whose window maths it imports).
"""

import json
import logging
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import collect

DATA = Path(os.environ.get("DATA", "/data"))
FEEDBACK = Path(os.environ.get("FEEDBACK", "/feedback/feedback.db"))
SHUTTER = os.environ.get("SHUTTER", collect.SHUTTER)
HLS = os.environ.get("HLS", "http://lidlesseye:8888/cam")
PORT = int(os.environ.get("PORT", "8080"))
INDEX = Path(__file__).with_name("index.html")
GUARD = timedelta(minutes=1)  # live is refused this long either side of a window
STATUS_TTL = 5  # seconds a shutter /status answer is reused (HLS asks many times a second)
NOTE_MAX = 4000
KINDS = tuple(collect.WINDOWS)

# raw/<date>/<kind>/<HHMM>/<file>: the only images there are, so far.
IMAGE = re.compile(r"raw/(\d{4}-\d{2}-\d{2})/(sunrise|sunset)/(\d{4})/(\d-ev[+-]\d+(?:\.\d+)?\.jpg)")
HLS_PATH = re.compile(r"[A-Za-z0-9_.-]*")

log = logging.getLogger("gallery")


# --- the store -------------------------------------------------------------

class Feedback:
    """One row per image: its vote (1 up, -1 down, 0 none) and a note."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.lock = threading.Lock()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            image TEXT PRIMARY KEY,
            vote INTEGER NOT NULL CHECK (vote IN (-1, 0, 1)),
            note TEXT NOT NULL DEFAULT '',
            updated TEXT NOT NULL)""")

    def put(self, image: str, vote: int, note: str) -> dict:
        updated = datetime.now(collect.TZ).isoformat(timespec="seconds")
        with self.lock:
            if vote == 0 and not note:
                self.db.execute("DELETE FROM feedback WHERE image = ?", (image,))
            else:
                self.db.execute(
                    "INSERT INTO feedback (image, vote, note, updated) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT (image) DO UPDATE SET vote = excluded.vote, note = excluded.note, "
                    "updated = excluded.updated", (image, vote, note, updated))
        return {"image": image, "vote": vote, "note": note, "updated": updated}

    def under(self, prefix: str) -> dict[str, dict]:
        """The feedback on every image whose path starts with prefix."""
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self.lock:
            rows = self.db.execute(
                "SELECT image, vote, note, updated FROM feedback WHERE image LIKE ? ESCAPE '\\' ORDER BY image",
                (f"{escaped}%",)).fetchall()
        return {image: {"vote": vote, "note": note, "updated": updated} for image, vote, note, updated in rows}


# --- the kept windows ------------------------------------------------------

def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def windows(root: Path) -> list[dict]:
    """Every window kept, newest first; one still running has no window.json yet."""
    found = []
    for day in sorted((root / "raw").glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]"), reverse=True):
        for kind in reversed(KINDS):  # sunset before sunrise: newest first
            folder = day / kind
            if not folder.is_dir():
                continue
            shots = sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name.isdigit())
            info = read_json(folder / "window.json") or {}
            found.append({"date": day.name, "kind": kind, "event": info.get("event"),
                          "kept": len(shots), "minutes": info.get("minutes"),
                          "cover": cover(folder, shots, info.get("event")), "done": bool(info)})
    return found


def cover(folder: Path, shots: list[str], event: str | None) -> str | None:
    """The image to show for a window: the 0 EV still at the sun's minute, else the middle one."""
    if not shots:
        return None
    at_event = event and f"{event[11:13]}{event[14:16]}"
    shot = folder / (at_event if at_event in shots else shots[len(shots) // 2])
    zero = sorted(p.name for p in shot.glob("*-ev+0.jpg"))
    return f"{shot.relative_to(folder.parents[2]).as_posix()}/{zero[0]}" if zero else None


def window_detail(root: Path, day: str, kind: str, feedback: Feedback) -> dict | None:
    folder = root / "raw" / day / kind
    if kind not in KINDS or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) or not folder.is_dir():
        return None
    shots = []
    for shot in sorted(p for p in folder.iterdir() if p.is_dir() and p.name.isdigit()):
        info = read_json(shot / "shot.json") or {}
        files = info.get("files") or sorted(p.name for p in shot.glob("*.jpg"))
        shots.append({"minute": shot.name, "offset": info.get("offset_minutes"),
                      "metered": info.get("metered"),
                      "files": [f for f in files if (shot / f).is_file()]})
    return {"date": day, "kind": kind, "window": read_json(folder / "window.json"),
            "shots": shots, "feedback": feedback.under(f"raw/{day}/{kind}/")}


def exif_thumbnail(jpeg: bytes) -> bytes | None:
    """The small JPEG rpicam-still embeds in its EXIF block (320x240), or None.

    The EXIF block is the APP1 segment right after the start marker; the
    thumbnail is the only JPEG inside it.
    """
    if jpeg[:4] != b"\xff\xd8\xff\xe1":
        return None
    end = 4 + int.from_bytes(jpeg[4:6], "big")
    app1 = jpeg[6:end]
    start = app1.find(b"\xff\xd8\xff")
    stop = app1.rfind(b"\xff\xd9")
    if start < 0 or stop < start:
        return None
    return app1[start:stop + 2]


# --- live or not -------------------------------------------------------------

def window_now(sun: dict[str, dict[str, str]], now: datetime) -> collect.Window | None:
    """The window now is in, give or take GUARD, if any."""
    for day in (now.date() - timedelta(days=1), now.date(), now.date() + timedelta(days=1)):
        for kind in KINDS:
            event = sun.get(day.isoformat(), {}).get(kind)
            if event is None:
                continue
            w = collect.window(kind, datetime.fromisoformat(event).replace(tzinfo=collect.TZ))
            if w.start - GUARD <= now < w.end + GUARD:
                return w
    return None


def next_window(sun: dict[str, dict[str, str]], now: datetime) -> collect.Window | None:
    upcoming = [collect.window(kind, datetime.fromisoformat(times[kind]).replace(tzinfo=collect.TZ))
                for times in sun.values() for kind in KINDS if kind in times]
    upcoming = [w for w in upcoming if w.start > now]
    return min(upcoming, key=lambda w: w.start, default=None)


class Live:
    """Whether the live view may play now, and why not."""

    def __init__(self, root: Path, status: Callable[[], dict], clock: Callable[[], datetime]):
        self.root = root
        self.status = status
        self.clock = clock
        self.cached: tuple[float, dict] | None = None
        self.lock = threading.Lock()

    def shutter(self) -> dict:
        with self.lock:
            if self.cached and time.monotonic() - self.cached[0] < STATUS_TTL:
                return self.cached[1]
        try:
            answer = self.status()
        except (OSError, ValueError) as e:
            answer = {"error": str(e)}
        with self.lock:
            self.cached = (time.monotonic(), answer)
        return answer

    def check(self) -> dict:
        now = self.clock()
        sun = read_json(self.root / "sun.json") or {}
        nxt = next_window(sun, now)
        state = {"allowed": True, "reason": None,
                 "next": nxt and {"kind": nxt.kind, "start": nxt.start.isoformat(), "end": nxt.end.isoformat()}}
        if (w := window_now(sun, now)) is not None:
            state.update(allowed=False, reason=f"{w.kind} window, {w.start:%H:%M}-{w.end:%H:%M}: the camera is taking photos")
            return state
        status = self.shutter()
        if "error" in status:
            state.update(allowed=False, reason="the camera's shutter isn't answering")
        elif status.get("hold_until"):
            until = datetime.fromtimestamp(status["hold_until"], collect.TZ)
            state.update(allowed=False, reason=f"the camera is held for photos until {until:%H:%M}")
        return state


def shutter_status() -> dict:
    with urllib.request.urlopen(f"{SHUTTER}/status", timeout=5) as resp:
        return json.load(resp)


# --- the server --------------------------------------------------------------

class Gallery(BaseHTTPRequestHandler):
    server_version = "lidlesseye-gallery"
    root: Path = DATA
    feedback: Feedback
    live: Live
    hls: str = HLS

    def log_message(self, format, *args):  # noqa: A002 (the base class's name)
        log.debug("%s %s", self.address_string(), format % args)

    def send(self, code: int, body: bytes, kind: str, cache: str = "no-store", extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (extra or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, value, code: int = 200) -> None:
        self.send(code, json.dumps(value).encode(), "application/json")

    def error(self, code: HTTPStatus, message: str | None = None) -> None:
        self.json({"error": message or code.phrase}, code)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        if path == "/":
            self.send(200, INDEX.read_bytes(), "text/html; charset=utf-8",
                      extra={"Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                        "script-src 'self' 'unsafe-inline'; img-src 'self'; "
                                                        "font-src data:; media-src 'self' blob:; worker-src blob:"})
        elif path == "/healthz":
            self.send(200, b"ok\n", "text/plain")
        elif path == "/api/windows":
            self.json(windows(self.root))
        elif m := re.fullmatch(r"/api/windows/([^/]+)/([^/]+)", path):
            detail = window_detail(self.root, m[1], m[2], self.feedback)
            self.json(detail) if detail else self.error(HTTPStatus.NOT_FOUND)
        elif path == "/api/feedback":
            self.json(self.feedback.under(""))
        elif path == "/api/live":
            self.json(self.live.check())
        elif path.startswith("/raw/"):
            self.image(path.removeprefix("/"), thumb="thumb" in parse_qs(url.query, keep_blank_values=True))
        elif path.startswith("/live/"):
            self.proxy(path.removeprefix("/live/"), url.query)
        else:
            self.error(HTTPStatus.NOT_FOUND)

    def do_PUT(self):
        if urlsplit(self.path).path != "/api/feedback":
            return self.error(HTTPStatus.NOT_FOUND)
        # A JSON body only: a page elsewhere can't send one here without a preflight, which this refuses.
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self.error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= 16384:
            return self.error(HTTPStatus.BAD_REQUEST, "body too big or empty")
        try:
            body = json.loads(self.rfile.read(length))
            image, vote, note = body["image"], body.get("vote", 0), body.get("note", "")
        except (ValueError, KeyError, TypeError):
            return self.error(HTTPStatus.BAD_REQUEST, "want {image, vote, note}")
        if not isinstance(image, str) or not IMAGE.fullmatch(image) or not (self.root / image).is_file():
            return self.error(HTTPStatus.NOT_FOUND, "no such image")
        if vote not in (-1, 0, 1) or isinstance(vote, bool) or not isinstance(note, str):
            return self.error(HTTPStatus.BAD_REQUEST, "vote is -1, 0 or 1; note is text")
        note = note.strip()
        if len(note) > NOTE_MAX:
            return self.error(HTTPStatus.BAD_REQUEST, f"note over {NOTE_MAX} characters")
        self.json(self.feedback.put(image, vote, note))

    def image(self, rel: str, thumb: bool) -> None:
        if not IMAGE.fullmatch(rel) or not (self.root / rel).is_file():
            return self.error(HTTPStatus.NOT_FOUND)
        data = (self.root / rel).read_bytes()
        if thumb:
            data = exif_thumbnail(data) or data
        self.send(200, data, "image/jpeg", cache="public, max-age=604800, immutable")

    def proxy(self, rest: str, query: str) -> None:
        """MediaMTX's HLS page, player and stream, unless the camera is busy."""
        if not HLS_PATH.fullmatch(rest):
            return self.error(HTTPStatus.NOT_FOUND)
        state = self.live.check()
        if not state["allowed"]:
            return self.error(HTTPStatus.LOCKED, state["reason"])
        url = f"{self.hls}/{rest}" + (f"?{query}" if query else "")
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                body, code, headers = resp.read(), resp.status, resp.headers
        except urllib.error.HTTPError as e:
            body, code, headers = e.read(), e.code, e.headers
        except OSError as e:
            return self.error(HTTPStatus.BAD_GATEWAY, f"the camera's stream: {e}")
        self.send(code, body, headers.get("Content-Type", "application/octet-stream"),
                  cache=headers.get("Cache-Control", "no-store"))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    Gallery.feedback = Feedback(FEEDBACK)
    Gallery.live = Live(DATA, shutter_status, lambda: datetime.now(collect.TZ))
    server = ThreadingHTTPServer(("", PORT), Gallery)
    server.daemon_threads = True
    log.info("serving %s on :%d, feedback in %s", DATA / "raw", PORT, FEEDBACK)
    server.serve_forever()


if __name__ == "__main__":
    main()
