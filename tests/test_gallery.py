"""The gallery (k8s_config/gallery/gallery.py): windows, feedback, live, the server."""

import io
import json
import threading
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import gallery

TZ = gallery.collect.TZ
SUN = {"2026-12-11": {"sunrise": "2026-12-11T07:14", "sunset": "2026-12-11T16:51"},
       "2026-12-12": {"sunrise": "2026-12-12T07:14", "sunset": "2026-12-12T16:51"}}
THUMB = b"\xff\xd8\xff\xdbTHUMB\xff\xd9"
MP4_BYTES = bytes(range(256)) * 4  # 1 KiB standing in for an MP4


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=TZ)


def jpeg(thumb: bytes = THUMB) -> bytes:
    """A JPEG as rpicam-still writes it: an EXIF block holding a thumbnail, then the image."""
    payload = b"Exif\x00\x00II*\x00" + b"\x00" * 20 + thumb + b"\x00" * 4
    app1 = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload
    return b"\xff\xd8" + app1 + b"\xff\xdbFULL IMAGE\xff\xd9"


def bracket(root: Path, day: str, kind: str, minute: str, offset: int) -> None:
    shot = root / "raw" / day / kind / minute
    shot.mkdir(parents=True)
    files = ["0-ev-2.jpg", "1-ev+0.jpg", "2-ev+2.jpg"]
    for name in files:
        (shot / name).write_bytes(jpeg())
    (shot / "shot.json").write_text(json.dumps({"files": files, "offset_minutes": offset,
                                                "metered": {"shutter_us": 99978, "gain": 6.9}}))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for i, minute in enumerate(["0712", "0713", "0714"]):
        bracket(tmp_path, "2026-12-11", "sunrise", minute, i - 2)
    (tmp_path / "raw/2026-12-11/sunrise/window.json").write_text(json.dumps(
        {"kind": "sunrise", "event": "2026-12-11T07:14:00-05:00", "kept": 3, "minutes": 40}))
    bracket(tmp_path, "2026-12-11", "sunset", "1636", -15)  # still running: no window.json
    bracket(tmp_path, "2026-12-10", "sunset", "1650", -1)
    (tmp_path / "sun.json").write_text(json.dumps(SUN))
    (tmp_path / "timelapse").mkdir()
    (tmp_path / "timelapse/2026-12-11-sunrise.mp4").write_bytes(MP4_BYTES)
    return tmp_path


@pytest.fixture
def feedback(tmp_path: Path) -> gallery.Feedback:
    return gallery.Feedback(tmp_path / "fb" / "feedback.db")


# --- windows ---------------------------------------------------------------

def test_windows_newest_first(root):
    found = gallery.windows(root)
    assert [(w["date"], w["kind"]) for w in found] == [
        ("2026-12-11", "sunset"), ("2026-12-11", "sunrise"), ("2026-12-10", "sunset")]
    running, done = found[0], found[1]
    assert not running["done"] and running["kept"] == 1 and running["minutes"] is None
    assert done["done"] and done["kept"] == 3 and done["minutes"] == 40
    assert done["cover"] == "raw/2026-12-11/sunrise/0714/1-ev+0.jpg"  # the sun's minute
    assert running["cover"] == "raw/2026-12-11/sunset/1636/1-ev+0.jpg"  # no event yet: the middle
    assert done["timelapse"].startswith("timelapse/2026-12-11-sunrise.mp4?v=")
    assert running["timelapse"] is None


def test_window_detail(root, feedback):
    feedback.put("raw/2026-12-11/sunrise/0714/1-ev+0.jpg", 1, "pink clouds")
    feedback.put("raw/2026-12-11/sunset/1636/1-ev+0.jpg", -1, "")
    detail = gallery.window_detail(root, "2026-12-11", "sunrise", feedback)
    assert [s["minute"] for s in detail["shots"]] == ["0712", "0713", "0714"]
    assert detail["shots"][2]["offset"] == 0
    assert detail["shots"][0]["files"] == ["0-ev-2.jpg", "1-ev+0.jpg", "2-ev+2.jpg"]
    assert list(detail["feedback"]) == ["raw/2026-12-11/sunrise/0714/1-ev+0.jpg"]


@pytest.mark.parametrize(("day", "kind"), [("2026-12-11", "noon"), ("../..", "sunrise"), ("2026-12-09", "sunrise")])
def test_window_detail_unknown(root, feedback, day, kind):
    assert gallery.window_detail(root, day, kind, feedback) is None


def test_exif_thumbnail():
    assert gallery.exif_thumbnail(jpeg()) == THUMB
    assert gallery.exif_thumbnail(b"\xff\xd8\xff\xdbno exif\xff\xd9") is None
    assert gallery.exif_thumbnail(jpeg(thumb=b"no thumbnail")) is None


# --- feedback --------------------------------------------------------------

def test_feedback_updates_and_clears(feedback):
    image = "raw/2026-12-11/sunrise/0714/1-ev+0.jpg"
    feedback.put(image, 1, "")
    feedback.put(image, -1, "roof too dark")
    stored = feedback.under("raw/")[image]
    assert (stored["vote"], stored["note"]) == (-1, "roof too dark")
    feedback.put(image, 0, "")
    assert feedback.under("") == {}


def test_feedback_prefix_is_literal(feedback):
    feedback.put("raw/2026-12-11/sunrise/0714/1-ev+0.jpg", 1, "")
    assert feedback.under("raw/2026-12-11/sunrise/") != {}
    assert feedback.under("raw/2026_12_11/") == {}  # _ isn't a wildcard
    assert feedback.under("raw/%") == {}


# --- live ------------------------------------------------------------------

@pytest.mark.parametrize(("now", "kind"), [
    ("2026-12-11T06:42", None),        # two minutes early
    ("2026-12-11T06:43", "sunrise"),   # the guard minute
    ("2026-12-11T07:24", "sunrise"),   # the guard minute after
    ("2026-12-11T07:25", None),
    ("2026-12-11T17:00", "sunset"),
])
def test_window_now(now, kind):
    w = gallery.window_now(SUN, at(now))
    assert (w and w.kind) == kind


def test_next_window():
    w = gallery.next_window(SUN, at("2026-12-11T17:30"))
    assert (w.kind, w.start) == ("sunrise", at("2026-12-12T06:44"))
    assert gallery.next_window(SUN, at("2026-12-13T00:00")) is None


def live(root: Path, now: str, status) -> gallery.Live:
    return gallery.Live(root, status, lambda: at(now))


def test_live_allowed(root):
    state = live(root, "2026-12-11T10:00", lambda: {"hold_until": None}).check()
    assert state["allowed"] and state["next"]["kind"] == "sunset"
    assert state["next"]["start"] == at("2026-12-11T16:36").isoformat()


def test_live_refused_in_a_window(root):
    def status():
        pytest.fail("no need to ask the shutter during a window")
    state = live(root, "2026-12-11T07:00", status).check()
    assert not state["allowed"] and "sunrise window, 06:44-07:24" in state["reason"]


def test_live_refused_while_held(root):
    # The shutter's /status gives the time in UTC, ISO 8601.
    until = "2026-12-11T15:30:00.123456+00:00"
    state = live(root, "2026-12-11T10:00", lambda: {"hold_until": until}).check()
    assert not state["allowed"] and "until 10:30" in state["reason"]


def test_live_refused_when_shutter_is_down(root):
    def status():
        raise OSError("no route to host")
    assert not live(root, "2026-12-11T10:00", status).check()["allowed"]


def test_live_reuses_the_shutters_answer(root):
    calls = []

    def status():
        calls.append(1)
        return {"hold_until": None}

    lv = live(root, "2026-12-11T10:00", status)
    lv.check()
    lv.check()
    assert len(calls) == 1


# --- the server --------------------------------------------------------------

class FakeHls(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        body = f"#EXTM3U {self.path}".encode()
        self.send_response(200 if self.path.startswith("/cam/") else 404)
        self.send_header("Content-Type", "application/vnd.apple.mpegurl")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(handler) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def site(root, feedback, monkeypatch):
    hls = serve(FakeHls)
    now = {"t": "2026-12-11T10:00"}
    monkeypatch.setattr(gallery.Gallery, "root", root)
    monkeypatch.setattr(gallery.Gallery, "feedback", feedback, raising=False)
    monkeypatch.setattr(gallery.Gallery, "live", gallery.Live(root, lambda: {"hold_until": None}, lambda: at(now["t"])),
                        raising=False)
    monkeypatch.setattr(gallery.Gallery, "hls", f"http://127.0.0.1:{hls.server_port}/cam")
    server = serve(gallery.Gallery)
    yield f"http://127.0.0.1:{server.server_port}", now
    server.shutdown()
    hls.shutdown()


def call(url: str, method: str = "GET", body=None, kind: str = "application/json"):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": kind})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_page_and_api(site):
    base, _ = site
    code, headers, body = call(f"{base}/")
    assert code == 200 and b"sun log" in body and "default-src 'self'" in headers["Content-Security-Policy"]
    code, _, body = call(f"{base}/api/windows")
    assert code == 200 and len(json.loads(body)) == 3
    code, _, body = call(f"{base}/api/windows/2026-12-11/sunrise")
    assert code == 200 and len(json.loads(body)["shots"]) == 3
    assert call(f"{base}/api/windows/2026-12-11/noon")[0] == 404


def test_images(site):
    base, _ = site
    code, headers, body = call(f"{base}/raw/2026-12-11/sunrise/0714/1-ev+0.jpg")
    assert code == 200 and body == jpeg() and headers["Content-Type"] == "image/jpeg"
    assert call(f"{base}/raw/2026-12-11/sunrise/0714/1-ev+0.jpg?thumb")[2] == THUMB
    for bad in ("/raw/2026-12-11/sunrise/0714/shot.json", "/raw/../sun.json", "/raw/2026-12-11/sunrise/0714/9-ev+0.jpg"):
        assert call(base + bad)[0] == 404, bad


def test_feedback_round_trip(site):
    base, _ = site
    image = "raw/2026-12-11/sunrise/0714/2-ev+2.jpg"
    code, _, body = call(f"{base}/api/feedback", "PUT", {"image": image, "vote": 1, "note": "  sky glows  "})
    assert code == 200 and json.loads(body)["note"] == "sky glows"
    stored = json.loads(call(f"{base}/api/feedback")[2])
    assert stored[image]["vote"] == 1


@pytest.mark.parametrize(("body", "kind", "code"), [
    ({"image": "raw/2026-12-11/sunrise/0714/1-ev+0.jpg", "vote": 1}, "text/plain", 415),
    ({"image": "raw/2026-12-11/sunrise/0759/1-ev+0.jpg", "vote": 1}, "application/json", 404),
    ({"image": "sun.json", "vote": 1}, "application/json", 404),
    ({"image": "raw/2026-12-11/sunrise/0714/1-ev+0.jpg", "vote": 2}, "application/json", 400),
    ({"image": "raw/2026-12-11/sunrise/0714/1-ev+0.jpg", "vote": True}, "application/json", 400),
    ({"image": "raw/2026-12-11/sunrise/0714/1-ev+0.jpg", "note": "x" * 4001}, "application/json", 400),
    ({"vote": 1}, "application/json", 400),
])
def test_feedback_refused(site, body, kind, code):
    base, _ = site
    assert call(f"{base}/api/feedback", "PUT", body, kind)[0] == code


def test_live_proxy(site):
    base, now = site
    code, _, body = call(f"{base}/live/index.m3u8?_HLS_msn=4")
    assert code == 200 and body == b"#EXTM3U /cam/index.m3u8?_HLS_msn=4"
    assert call(f"{base}/live/..%2Fsecret")[0] == 404
    now["t"] = "2026-12-11T16:40"
    code, _, body = call(f"{base}/live/index.m3u8")
    assert code == 423 and "sunset window" in json.loads(body)["error"]
    assert not json.loads(call(f"{base}/api/live")[2])["allowed"]



def test_parse_feedback_bad_length(root):
    with pytest.raises(gallery.Refused) as e:
        gallery.parse_feedback(root, "application/json", "lots", lambda n: b"")
    assert e.value.code == 400


@pytest.mark.parametrize(("header", "span"), [
    (None, None), ("bytes=0-", (0, 1023)), ("bytes=0-1", (0, 1)), ("bytes=100-99999", (100, 1023)),
    ("bytes=-24", (1000, 1023)), ("bytes=-5000", (0, 1023)), ("items=0-5", None), ("bytes=-", None),
    ("bytes=0-1,5-9", None),  # several spans: the whole file instead
])
def test_byte_range(header, span):
    assert gallery.byte_range(header, 1024) == span


def test_copy_range():
    out = io.BytesIO()
    gallery.copy_range(io.BytesIO(MP4_BYTES * 100), 1000, 70_000, out)
    assert out.getvalue() == (MP4_BYTES * 100)[1000:71_000]


def test_byte_range_unsatisfiable():
    with pytest.raises(ValueError):
        gallery.byte_range("bytes=2000-", 1024)


def ranged(url: str, span: str | None = None):
    req = urllib.request.Request(url, headers={"Range": span} if span else {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_the_stop_motion(site):
    base, _ = site
    url = f"{base}/timelapse/2026-12-11-sunrise.mp4"
    code, headers, body = ranged(url)
    assert (code, body, headers["Content-Type"], headers["Accept-Ranges"]) == (200, MP4_BYTES, "video/mp4", "bytes")
    code, headers, body = ranged(url, "bytes=1000-")
    assert (code, body, headers["Content-Range"]) == (206, MP4_BYTES[1000:], "bytes 1000-1023/1024")
    assert ranged(url, "bytes=5000-")[0] == 416
    detail = json.loads(call(f"{base}/api/windows/2026-12-11/sunrise")[2])
    assert ranged(f"{base}/{detail['timelapse']}")[2] == MP4_BYTES  # the versioned URL the page uses
    for bad in ("2026-12-11-sunset.mp4", "..%2Fsun.json", "2026-12-11-sunrise.mkv"):
        assert ranged(f"{base}/timelapse/{bad}")[0] == 404, bad
