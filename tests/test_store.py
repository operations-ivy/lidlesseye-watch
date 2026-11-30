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
