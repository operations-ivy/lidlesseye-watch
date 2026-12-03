import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from lidless_watch.detect import annotate
from lidless_watch.store import Store
from lidless_watch.web import make_server
from tests.helpers import FakeDetector, scene, sighting


@pytest.fixture
def site(tmp_path):
    """A store with two frames (one with nothing found) and the page's server on it; its base URL."""
    store = Store(tmp_path)
    now = time.time()
    frame = scene()
    found = FakeDetector()(frame)
    store.add(now - 60, 0.3, frame, annotate(frame, found), found)
    store.add(now, 0.1, frame, frame, [])
    crop = frame[:112, :112]
    store.add_sighting(sighting(now - 30, "Airplane"), crop, frame)
    store.add_sighting(sighting(now - 20, "Sky", accepted=False), crop, None)
    server = make_server(store, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def get(url: str):
    with urllib.request.urlopen(url) as r:
        body = r.read()
        return json.loads(body) if r.headers["Content-Type"] == "application/json" else body


def test_the_page_and_health(site):
    assert b"LIDLESSEYE" in get(site + "/")
    assert get(site + "/health") == b"ok"
    assert b"lidless_watch_frames_total" in get(site + "/metrics")


def test_latest_and_one_frame(site):
    latest = get(site + "/api/latest")
    assert latest["detections"] == [] and latest["sighted"] == {"Airplane": 1}  # the rejected Sky isn't
    first = get(f"{site}/api/frame/{latest['id'] - 1}")
    assert {d["label"] for d in first["detections"]} == {"Person", "Bird"}
    assert get(f"{site}/img/{first['boxes']}")[:2] == b"\xff\xd8"  # a JPEG


def test_search_by_label_and_the_days_labels(site):
    frames = get(site + "/api/frames?label=person")
    assert len(frames) == 1 and frames[0]["labels"] == {"Bird": 2, "Person": 1}
    assert [f["sighted"] for f in get(site + "/api/frames")] == [{"Airplane": 1}, {}]
    assert {row["label"] for row in get(site + "/api/labels?hours=24")} == {"Person", "Bird", "Airplane"}
    assert len(get(site + "/api/frames?label=airplane")) == 1  # sighted in the latest frame's minute


def test_sightings(site):
    [plane] = get(site + "/api/sightings")
    assert plane["label"] == "Airplane" and plane["accepted"]
    assert get(f"{site}/img/{plane['image']}")[:2] == b"\xff\xd8"
    assert get(f"{site}/api/sighting/{plane['id']}")["scores"] == {"Airplane": 0.8, "Sky": 0.2}
    [sky] = get(site + "/api/sightings?rejected=1")
    assert sky["label"] == "Sky" and sky["image"] is None
    assert get(site + "/api/sightings?label=bird") == []
    assert [r["label"] for r in get(site + "/api/sighted?hours=24")] == ["Airplane"]
    assert b"lidless_watch_sightings_total" in get(site + "/metrics")


@pytest.mark.parametrize("path", ["/api/frame/999", "/api/sighting/999", "/img/../watch.db", "/img/nope.jpg", "/nowhere"])
def test_unknown_things_are_404(site, path):
    with pytest.raises(urllib.error.HTTPError) as err:
        get(site + path)
    assert err.value.code == 404


@pytest.mark.parametrize("query", ["limit=lots&before=yesterday", "limit=nan", "limit=inf&before=nan"])
def test_bad_numbers_fall_back_to_defaults(site, query):
    assert len(get(f"{site}/api/frames?{query}")) == 2
