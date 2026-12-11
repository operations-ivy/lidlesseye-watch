"""The photographer's gallery: lidlesseye.brick.nozdormu.cloud.

It shows every sunrise and sunset window the collector kept: first its stop
motion (DATA/timelapse/<date>-<kind>.mp4, timelapse/timelapse.sh), then a
bracket a minute (DATA/raw/<date>/<kind>/<HHMM>/). It takes a thumbs up or
down and a note on any image (the user, 2026-12-11). Nothing acts on the feedback: it is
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
from typing import BinaryIO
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
VIDEO = re.compile(r"\d{4}-\d{2}-\d{2}-(?:sunrise|sunset)\.mp4")
CHUNK = 1 << 16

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


def timelapse(root: Path, day: str, kind: str) -> str | None:
    """The window's stop motion, versioned by its time (it's made again
    when the window is), or None while it isn't made yet."""
    video = root / "timelapse" / f"{day}-{kind}.mp4"
    try:
        return f"timelapse/{video.name}?v={video.stat().st_mtime_ns}"
    except OSError:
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
                          "cover": cover(folder, shots, info.get("event")), "done": bool(info),
                          "timelapse": timelapse(root, day.name, kind)})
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
    return {"date": day, "kind": kind,
            "window": read_json(folder / "window.json"),
            "timelapse": timelapse(root, day, kind),
            "shots": shots, "feedback": feedback.under(f"raw/{day}/{kind}/")}


def exif_thumbnail(jpeg: bytes) -> bytes | None:
    """The small JPEG rpicam-still embeds in its EXIF block (320x240), or None.

    The EXIF block is the APP1 segment right after the start marker; the
    thumbnail is the only JPEG inside it.
    """
    if not jpeg.startswith(b"\xff\xd8\xff\xe1"):  # start of image, then APP1
        return None
    end = 4 + int.from_bytes(jpeg[4:6], "big")  # APP1's length counts its own two bytes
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

    def refusal(self, sun: dict[str, dict[str, str]], now: datetime) -> str | None:
        """Why the live view may not play now, or None when it may."""
        if (w := window_now(sun, now)) is not None:
            return f"{w.kind} window, {w.start:%H:%M}-{w.end:%H:%M}: the camera is taking photos"
        status = self.shutter()
        if "error" in status:
            return "the camera's shutter isn't answering"
        if raw := status.get("hold_until"):  # ISO 8601, in UTC
            until = datetime.fromisoformat(raw).astimezone(collect.TZ)
            return f"the camera is held for photos until {until:%H:%M}"
        return None

    def check(self) -> dict:
        now = self.clock()
        sun = read_json(self.root / "sun.json") or {}
        reason = self.refusal(sun, now)
        nxt = next_window(sun, now)
        return {"allowed": reason is None, "reason": reason,
                "next": {"kind": nxt.kind, "start": nxt.start.isoformat(), "end": nxt.end.isoformat()} if nxt else None}


def shutter_status() -> dict:
    with urllib.request.urlopen(f"{SHUTTER}/status", timeout=5) as resp:
        return json.load(resp)


# --- the server --------------------------------------------------------------

def copy_range(src: BinaryIO, start: int, length: int, out: BinaryIO) -> None:
    """length bytes of src from start, to out, a chunk at a time."""
    src.seek(start)
    while length > 0 and (chunk := src.read(min(CHUNK, length))):
        out.write(chunk)
        length -= len(chunk)


def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """A Range header's one span as (first, last) byte, None for the whole
    file (no header, or one this ignores), ValueError when it can't be met."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if not m or not (m[1] or m[2]):
        return None
    if m[1]:
        first, last = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
    else:  # the last N bytes
        first, last = max(size - int(m[2]), 0), size - 1
    if first > last:
        raise ValueError(header)
    return first, last


class Refused(Exception):
    """A request this server turns down: its status and why."""

    def __init__(self, code: HTTPStatus, message: str | None = None):
        super().__init__(message or code.phrase)
        self.code = code


def parse_feedback(root: Path, kind: str, length: str | None, read: Callable[[int], bytes]) -> tuple[str, int, str]:
    """A PUT /api/feedback request's image, vote and note, or Refused."""
    # A JSON body only: a page elsewhere can't send one here without a preflight, which this refuses.
    if kind.split(";")[0].strip() != "application/json":
        raise Refused(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
    try:
        size = int(length or 0)
    except ValueError:
        raise Refused(HTTPStatus.BAD_REQUEST, "bad Content-Length") from None
    if not 0 < size <= 16384:
        raise Refused(HTTPStatus.BAD_REQUEST, "body too big or empty")
    try:
        body = json.loads(read(size))
        image, vote, note = body["image"], body.get("vote", 0), body.get("note", "")
    except (ValueError, KeyError, TypeError, AttributeError):
        raise Refused(HTTPStatus.BAD_REQUEST, "want {image, vote, note}") from None
    if not isinstance(image, str) or not IMAGE.fullmatch(image) or not (root / image).is_file():
        raise Refused(HTTPStatus.NOT_FOUND, "no such image")
    if isinstance(vote, bool) or vote not in (-1, 0, 1) or not isinstance(note, str):
        raise Refused(HTTPStatus.BAD_REQUEST, "vote is -1, 0 or 1; note is text")
    note = note.strip()
    if len(note) > NOTE_MAX:
        raise Refused(HTTPStatus.BAD_REQUEST, f"note over {NOTE_MAX} characters")
    return image, vote, note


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

    def send_json(self, value, code: int = HTTPStatus.OK) -> None:
        self.send(code, json.dumps(value).encode(), "application/json")

    def error(self, code: HTTPStatus, message: str | None = None) -> None:
        self.send_json({"error": message or code.phrase}, code)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        if path == "/":
            self.send(HTTPStatus.OK, INDEX.read_bytes(), "text/html; charset=utf-8",
                      extra={"Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                                        "script-src 'self' 'unsafe-inline'; img-src 'self'; "
                                                        "font-src data:; media-src 'self' blob:; worker-src blob:"})
        elif path == "/healthz":
            self.send(HTTPStatus.OK, b"ok\n", "text/plain")
        elif path == "/api/windows":
            self.send_json(windows(self.root))
        elif m := re.fullmatch(r"/api/windows/([^/]+)/([^/]+)", path):
            detail = window_detail(self.root, m[1], m[2], self.feedback)
            if detail is None:
                self.error(HTTPStatus.NOT_FOUND)
            else:
                self.send_json(detail)
        elif path == "/api/feedback":
            self.send_json(self.feedback.under(""))
        elif path == "/api/live":
            self.send_json(self.live.check())
        elif path.startswith("/raw/"):
            self.image(path.removeprefix("/"), thumb="thumb" in parse_qs(url.query, keep_blank_values=True))
        elif path.startswith("/timelapse/"):
            self.video(path.removeprefix("/timelapse/"))
        elif path.startswith("/live/"):
            self.proxy(path.removeprefix("/live/"), url.query)
        else:
            self.error(HTTPStatus.NOT_FOUND)

    def do_PUT(self):
        if urlsplit(self.path).path != "/api/feedback":
            self.error(HTTPStatus.NOT_FOUND)
            return
        try:
            image, vote, note = parse_feedback(self.root, self.headers.get("Content-Type", ""),
                                               self.headers.get("Content-Length"), self.rfile.read)
        except Refused as e:
            self.error(e.code, str(e))
            return
        self.send_json(self.feedback.put(image, vote, note))

    def image(self, rel: str, thumb: bool) -> None:
        if not IMAGE.fullmatch(rel) or not (self.root / rel).is_file():
            self.error(HTTPStatus.NOT_FOUND)
            return
        data = (self.root / rel).read_bytes()
        if thumb:
            data = exif_thumbnail(data) or data
        self.send(HTTPStatus.OK, data, "image/jpeg", cache="public, max-age=604800, immutable")

    def video(self, name: str) -> None:
        """A stop motion, in byte ranges when asked: browsers seek and loop video that way."""
        path = self.root / "timelapse" / name
        if not VIDEO.fullmatch(name) or not path.is_file():
            self.error(HTTPStatus.NOT_FOUND)
            return
        size = path.stat().st_size
        try:
            span = byte_range(self.headers.get("Range"), size)
        except ValueError:
            self.send(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, b"", "text/plain",
                      extra={"Content-Range": f"bytes */{size}"})
            return
        start, end = span or (0, size - 1)
        self.send_response(HTTPStatus.PARTIAL_CONTENT if span else HTTPStatus.OK)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "public, max-age=604800, immutable")  # the URL carries its version
        if span:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with path.open("rb") as f:
                copy_range(f, start, end - start + 1, self.wfile)
        except (BrokenPipeError, ConnectionResetError):
            pass  # a browser seeking or looping drops a request mid-video: routine

    def proxy(self, rest: str, query: str) -> None:
        """MediaMTX's HLS page, player and stream, unless the camera is busy."""
        if not HLS_PATH.fullmatch(rest):
            self.error(HTTPStatus.NOT_FOUND)
            return
        state = self.live.check()
        if not state["allowed"]:
            self.error(HTTPStatus.LOCKED, state["reason"])
            return
        url = f"{self.hls}/{rest}" + (f"?{query}" if query else "")
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                body, code, headers = resp.read(), resp.status, resp.headers
        except urllib.error.HTTPError as e:
            body, code, headers = e.read(), e.code, e.headers
        except OSError as e:
            self.error(HTTPStatus.BAD_GATEWAY, f"the camera's stream: {e}")
            return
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
