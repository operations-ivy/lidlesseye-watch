import sqlite3
import time
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest

from lidless_watch.detect import annotate
from lidless_watch.store import Store
from tests.helpers import FakeDetector, scene, sighting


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


CROP = np.zeros((112, 112, 3), np.uint8)


def test_sightings_are_kept_and_found(store):
    now = time.time()
    first = store.add_sighting(sighting(now - 100), CROP, scene())
    store.add_sighting(sighting(now - 50, "Airplane"), CROP, scene())
    store.add_sighting(sighting(now - 10, "Sky", accepted=False), CROP, None)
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
    now = time.time()
    store.add_sighting(sighting(now - 40 * 86400), CROP, scene())
    store.prune(30, now)
    assert store.sightings() == []


@pytest.fixture
def old_db(tmp_path):
    """A 0.3.1 database: a sightings table without the contrast columns, and one row."""
    with closing(sqlite3.connect(tmp_path / "watch.db")) as db, db:
        db.executescript(
            "CREATE TABLE sightings (id INTEGER PRIMARY KEY, start REAL NOT NULL, end REAL NOT NULL,"
            " zone TEXT NOT NULL, label TEXT NOT NULL, probability REAL NOT NULL, accepted INTEGER NOT NULL,"
            " frames INTEGER NOT NULL, travel REAL NOT NULL, speed REAL NOT NULL, straightness REAL NOT NULL,"
            " area INTEGER NOT NULL, x1 INTEGER NOT NULL, y1 INTEGER NOT NULL, x2 INTEGER NOT NULL,"
            " y2 INTEGER NOT NULL, scores TEXT NOT NULL, crop TEXT NOT NULL, image TEXT);"
            "INSERT INTO sightings VALUES (1, 1, 2, 'sky', 'Bird', 0.8, 1, 5, 1, 1, 1, 4, 0, 0, 2, 2, '{}',"
            " 'c.jpg', NULL);")
    return tmp_path


def test_an_old_database_gains_the_contrast_columns(old_db):
    store = Store(old_db)
    old = store.sighting(1)
    assert old["label"] == "Bird"
    assert old["contrast"] is None and old["max_contrast"] is None


def test_sightings_keep_their_contrast(store):
    new = store.add_sighting(replace(sighting(time.time()), contrast=31.0, max_contrast=44.0), CROP, scene())
    got = store.sighting(new)
    assert (got["contrast"], got["max_contrast"]) == (31.0, 44.0)


def test_a_frame_carries_what_was_sighted_in_the_interval_up_to_it(store):
    now = time.time()
    frame_id = add(store, now, found=[])
    for start, label in ((now - 30, "Airplane"), (now - 20, "Airplane"), (now - 61, "Bird")):  # Bird ends at -59
        store.add_sighting(sighting(start, label), CROP, scene())
    store.add_sighting(sighting(now - 90, "Squirrel"), CROP, scene())  # over before the minute
    store.add_sighting(sighting(now + 5, "Helicopter"), CROP, scene())  # after the frame
    store.add_sighting(sighting(now - 10, "Sky", accepted=False), CROP, None)  # rejected
    [got] = store.frames()
    assert got["labels"] == {} and got["sighted"] == {"Airplane": 2, "Bird": 1}
    assert store.frame(frame_id)["sighted"] == {"Airplane": 2, "Bird": 1}
    assert store.frame(frame_id, window=29)["sighted"] == {"Airplane": 2}
    assert store.latest(window=5)["sighted"] == {}


def test_subjects_and_search_take_in_what_was_sighted(store):
    now = time.time()
    with_bird = add(store, now - 600)  # detects Bird ×2, Person
    plain = add(store, now, found=[])
    store.add_sighting(sighting(now - 30, "Airplane"), CROP, scene())  # in plain's minute
    store.add_sighting(sighting(now - 300, "Squirrel"), CROP, scene())  # in no frame's minute
    store.add_sighting(sighting(now - 20, "Helicopter", accepted=False), CROP, None)
    subjects = {row["label"]: (row["frames"], row["last"]) for row in store.labels(now - 3600)}
    assert subjects == {"Bird": (1, now - 600), "Person": (1, now - 600), "Airplane": (1, now)}
    assert [f["id"] for f in store.frames(label="airplane")] == [plain]
    assert [f["id"] for f in store.frames(label="bird")] == [with_bird]
    assert store.frames(label="squirrel") == store.frames(label="helicopter") == []
    assert {row["label"] for row in store.labels(now - 3600, window=10)} == {"Bird", "Person"}
