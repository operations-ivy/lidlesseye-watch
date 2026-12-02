import time

import pytest

from lidless_watch.detect import annotate
from lidless_watch.store import Store
from tests.helpers import FakeDetector, scene


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path)


def add(store, at, found=None):
    frame = scene()
    found = FakeDetector()(frame) if found is None else found
    return store.add(at, 0.2, frame, annotate(frame, found), found)


def test_a_frame_is_kept_with_its_detections_and_images(store):
    now = time.time()
    frame_id = add(store, now)
    got = store.frame(frame_id)
    assert got["at"] == now and (got["width"], got["height"]) == (1920, 1080)
    assert [d["label"] for d in got["detections"]] == ["Person", "Bird", "Bird"]  # most confident first
    assert got["detections"][0]["box"] == [100, 200, 300, 700]
    assert store.path(got["image"]) and store.path(got["boxes"])
    assert store.latest()["id"] == frame_id


def test_frames_are_found_by_label_any_case(store):
    now = time.time()
    with_bird = add(store, now - 120)
    add(store, now - 60, found=[])
    assert [f["id"] for f in store.frames(label="bird")] == [with_bird]
    assert store.frames(label="bird")[0]["labels"] == {"Bird": 2, "Person": 1}
    assert len(store.frames()) == 2
    assert [f["id"] for f in store.frames(before=now - 90)] == [with_bird]


def test_labels_count_frames_not_boxes(store):
    now = time.time()
    add(store, now - 120)
    add(store, now - 60)
    labels = {row["label"]: row for row in store.labels(now - 3600)}
    assert labels["Bird"]["frames"] == 2 and labels["Bird"]["last"] == now - 60


def test_old_days_are_pruned(store):
    now = time.time()
    add(store, now - 40 * 86400)
    keep = add(store, now)
    assert store.prune(30, now) == 1
    assert [f["id"] for f in store.frames()] == [keep]
    assert len([d for d in store.images.iterdir() if d.is_dir()]) == 1


def test_paths_outside_the_frames_folder_are_refused(store):
    add(store, time.time())
    (store.root / "secret.txt").write_text("no")
    assert store.path("../secret.txt") is None
    assert store.path("../watch.db") is None


def sighting(start, label="Bird", accepted=True):
    from lidless_watch.judge import Sighting

    return Sighting(start, start + 2, "sky", label, 0.8, accepted, 10, 120.0, 60.0, 0.97, 48,
                    (300, 200, 312, 204), {label: 0.8, "Sky": 0.2}, ((306, 202), (426, 202)))


def test_sightings_are_kept_and_found(store):
    import numpy as np

    now = time.time()
    crop = np.zeros((112, 112, 3), np.uint8)
    first = store.add_sighting(sighting(now - 100), crop, scene())
    store.add_sighting(sighting(now - 50, "Airplane"), crop, scene())
    store.add_sighting(sighting(now - 10, "Sky", accepted=False), crop, None)
    got = store.sightings()
    assert [s["label"] for s in got] == ["Airplane", "Bird"]
    assert got[1]["box"] == [300, 200, 312, 204] and got[1]["scores"] == {"Bird": 0.8, "Sky": 0.2}
    assert store.path(got[1]["image"]) is not None and store.path(got[1]["crop"]) is not None
    [rejected] = store.sightings(accepted=False)
    assert rejected["label"] == "Sky" and rejected["image"] is None
    assert [s["label"] for s in store.sightings(label="bird")] == ["Bird"]
    assert [s["label"] for s in store.sightings(before=now - 60)] == ["Bird"]
    assert store.sighting(first)["label"] == "Bird" and store.sighting(999) is None
    assert {r["label"]: r["sightings"] for r in store.sighting_labels(now - 3600)} == {"Bird": 1, "Airplane": 1}


def test_old_sightings_are_pruned(store):
    import numpy as np

    now = time.time()
    store.add_sighting(sighting(now - 40 * 86400), np.zeros((112, 112, 3), np.uint8), scene())
    store.prune(30, now)
    assert store.sightings() == []
