"""Processed frames, sightings, and what was found in them, on disk.

Under DATA: frames/<date>/<HHMMSS>.jpg (the frame as it came) and
<HHMMSS>.boxes.jpg (with the detections drawn), local time, and watch.db
(SQLite) indexing both: a row per frame, a row per detection, so the page can
ask "every frame with a cat in it". Read back, a frame also carries what was
sighted in the snapshot interval leading up to it (`sighted`), since the zones
and the verifier leave most snapshots with no detections at all; searching by
label and counting labels take those sightings in too.

A sighting (a moving thing the verifier looked at, judge.py) keeps its crop,
<HHMMSS.mmm>-<zone>.crop.jpg, and when it was accepted the frame with its path
drawn, .sighting.jpg, in the same day folders, with a row in watch.db.
Days older than keep_days are dropped.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from .detect import Detection

if TYPE_CHECKING:
    from .judge import Sighting

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY,
    at REAL NOT NULL,           -- unix time the frame was taken
    change REAL NOT NULL,       -- share of the view that changed (change.py)
    image TEXT NOT NULL,        -- paths under DATA/frames
    boxes TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS frames_at ON frames (at);
CREATE TABLE IF NOT EXISTS detections (
    frame_id INTEGER NOT NULL REFERENCES frames (id) ON DELETE CASCADE,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    x1 INTEGER NOT NULL, y1 INTEGER NOT NULL, x2 INTEGER NOT NULL, y2 INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS detections_label ON detections (label COLLATE NOCASE, frame_id);
CREATE INDEX IF NOT EXISTS detections_frame ON detections (frame_id);
CREATE TABLE IF NOT EXISTS sightings (
    id INTEGER PRIMARY KEY,
    start REAL NOT NULL,        -- unix times it was first and last seen
    end REAL NOT NULL,
    zone TEXT NOT NULL,
    label TEXT NOT NULL,        -- the verifier's top choice
    probability REAL NOT NULL,
    accepted INTEGER NOT NULL,  -- 1: a target the verifier was sure enough of
    frames INTEGER NOT NULL,
    travel REAL NOT NULL,       -- pixels, first to last
    speed REAL NOT NULL,        -- pixels a second
    straightness REAL NOT NULL, -- 1: a straight line
    area INTEGER NOT NULL,
    x1 INTEGER NOT NULL, y1 INTEGER NOT NULL, x2 INTEGER NOT NULL, y2 INTEGER NOT NULL,
    scores TEXT NOT NULL,       -- JSON: each choice's probability
    crop TEXT NOT NULL,         -- paths under DATA/frames
    image TEXT,                 -- the frame with the path drawn; NULL when rejected
    contrast REAL,              -- grey levels it stood out by in the judged frame; NULL before 0.3.2
    max_contrast REAL           -- ... and where it was clearest
);
CREATE INDEX IF NOT EXISTS sightings_start ON sightings (accepted, start);
CREATE INDEX IF NOT EXISTS sightings_label ON sightings (label COLLATE NOCASE, start);
"""
JPEG_QUALITY = 85
# A sighting (s) belongs to a frame (f) when it was seen in the window seconds
# (the snapshot interval) up to the frame; one parameter: the window.
IN_WINDOW = "s.accepted = 1 AND s.start <= f.at AND s.end > f.at - ?"


class Store:
    """The frames folder and watch.db under one root; safe to use from several threads."""

    def __init__(self, root: Path):
        self.root = root
        self.images = root / "frames"
        self.images.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("PRAGMA journal_mode = WAL")  # kept in the file: once is enough
            db.executescript(SCHEMA)
            have = {row["name"] for row in db.execute("PRAGMA table_info(sightings)")}
            for column in ("contrast", "max_contrast"):  # added in 0.3.2
                if column not in have:
                    db.execute(f"ALTER TABLE sightings ADD COLUMN {column} REAL")

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """A connection per use: the watcher and the page's threads each get their own."""
        db = sqlite3.connect(self.root / "watch.db", timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    # ------------------------------------------------------------ writing
    def add(self, at: float, change: float, frame: np.ndarray, boxes: np.ndarray,
            detections: list[Detection]) -> int:
        stamp = time.localtime(at)
        day = time.strftime("%Y-%m-%d", stamp)
        name = time.strftime("%H%M%S", stamp)
        (self.images / day).mkdir(exist_ok=True)
        image, drawn = f"{day}/{name}.jpg", f"{day}/{name}.boxes.jpg"
        self._write(image, frame)
        self._write(drawn, boxes)
        height, width = frame.shape[:2]
        with self._db() as db:
            frame_id = db.execute("INSERT INTO frames (at, change, image, boxes, width, height) VALUES (?, ?, ?, ?, ?, ?)",
                                  (at, change, image, drawn, width, height)).lastrowid
            if frame_id is None:
                raise RuntimeError("the frame wasn't stored")
            db.executemany("INSERT INTO detections VALUES (?, ?, ?, ?, ?, ?, ?)",
                           [(frame_id, d.label, d.confidence, *d.box) for d in detections])
            return frame_id

    def _write(self, rel: str, picture: np.ndarray) -> None:
        ok, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise ValueError(f"couldn't encode {rel}")
        part = self.images / f"{rel}.part"
        part.write_bytes(jpeg.tobytes())
        part.replace(self.images / rel)

    def add_sighting(self, sighting: Sighting, crop: np.ndarray, drawn: np.ndarray | None) -> int:
        """A sighting, its crop and (when accepted) its drawn frame."""
        stamp = time.localtime(sighting.start)
        day = time.strftime("%Y-%m-%d", stamp)
        name = f"{time.strftime('%H%M%S', stamp)}.{int(sighting.start * 1000) % 1000:03d}-{sighting.zone}"
        (self.images / day).mkdir(exist_ok=True)
        crop_rel = f"{day}/{name}.crop.jpg"
        self._write(crop_rel, crop)
        image_rel = None
        if drawn is not None:
            image_rel = f"{day}/{name}.sighting.jpg"
            self._write(image_rel, drawn)
        s = sighting
        with self._db() as db:
            sighting_id = db.execute(
                "INSERT INTO sightings (start, end, zone, label, probability, accepted, frames, travel, speed, "
                "straightness, area, x1, y1, x2, y2, scores, crop, image, contrast, max_contrast) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (s.start, s.end, s.zone, s.label, s.probability, int(s.accepted), s.frames, s.travel, s.speed,
                 s.straightness, s.area, *s.box, json.dumps(s.scores), crop_rel, image_rel, s.contrast,
                 s.max_contrast)).lastrowid
        if sighting_id is None:
            raise RuntimeError("the sighting wasn't stored")
        return sighting_id

    def prune(self, keep_days: int, now: float | None = None) -> int:
        """Drop frames older than keep_days, and their day folders. How many frames went."""
        cutoff = (time.time() if now is None else now) - keep_days * 86400
        with self._db() as db:
            gone = db.execute("DELETE FROM frames WHERE at < ?", (cutoff,)).rowcount
            db.execute("DELETE FROM sightings WHERE start < ?", (cutoff,))
        oldest = date.fromtimestamp(cutoff)
        for day in self.images.iterdir():
            try:
                when = date.fromisoformat(day.name)
            except ValueError:
                continue  # only the day folders this store made
            if day.is_dir() and when < oldest:
                shutil.rmtree(day)
        return gone

    # ------------------------------------------------------------ reading
    def path(self, rel: str) -> Path | None:
        """A stored image's file, or None for anything outside frames/."""
        path = (self.images / rel).resolve()
        return path if path.is_file() and path.is_relative_to(self.images.resolve()) else None

    def latest_image(self) -> Path | None:
        with self._db() as db:
            row = db.execute("SELECT image FROM frames ORDER BY at DESC LIMIT 1").fetchone()
        return self.path(row["image"]) if row else None

    @staticmethod
    def _counted(db: sqlite3.Connection, sql: str, args: tuple[Any, ...]) -> dict[int, dict[str, int]]:
        """Rows of (frame_id, label, n), most first, as {frame_id: {label: n}}."""
        counts: dict[int, dict[str, int]] = {}
        for c in db.execute(sql, args):
            counts.setdefault(c["frame_id"], {})[c["label"]] = c["n"]
        return counts

    @classmethod
    def _detected(cls, db: sqlite3.Connection, frame_ids: list[int]) -> dict[int, dict[str, int]]:
        """Each frame's detections, counted by label."""
        marks = ",".join("?" * len(frame_ids))
        return cls._counted(db, f"SELECT frame_id, label, COUNT(*) AS n FROM detections WHERE frame_id IN ({marks}) "
                                "GROUP BY frame_id, label ORDER BY n DESC, label", tuple(frame_ids))

    @classmethod
    def _sighted(cls, db: sqlite3.Connection, frame_ids: list[int], window: float) -> dict[int, dict[str, int]]:
        """Each frame's accepted sightings, counted by class: those seen at any
        time in the window seconds up to the frame."""
        marks = ",".join("?" * len(frame_ids))
        return cls._counted(db, f"SELECT f.id AS frame_id, s.label, COUNT(*) AS n FROM frames f JOIN sightings s "
                                f"ON {IN_WINDOW} WHERE f.id IN ({marks}) "
                                "GROUP BY f.id, s.label ORDER BY n DESC, s.label", (window, *frame_ids))

    def frame(self, frame_id: int, window: float = 60) -> dict[str, Any] | None:
        """One frame, its detections, and what was sighted in the window seconds up to it."""
        with self._db() as db:
            row = db.execute("SELECT * FROM frames WHERE id = ?", (frame_id,)).fetchone()
            if row is None:
                return None
            found = db.execute("SELECT label, confidence, x1, y1, x2, y2 FROM detections WHERE frame_id = ? "
                               "ORDER BY confidence DESC", (frame_id,)).fetchall()
            sighted = self._sighted(db, [frame_id], window)
        return {**dict(row), "detections": [
            {"label": d["label"], "confidence": d["confidence"], "box": [d["x1"], d["y1"], d["x2"], d["y2"]]}
            for d in found], "sighted": sighted.get(frame_id, {})}

    def latest(self, window: float = 60) -> dict[str, Any] | None:
        with self._db() as db:
            row = db.execute("SELECT id FROM frames ORDER BY at DESC LIMIT 1").fetchone()
        return self.frame(row["id"], window) if row else None

    def frames(self, limit: int = 60, before: float | None = None, label: str | None = None,
               window: float = 60) -> list[dict[str, Any]]:
        """The newest frames (before a time, with a label: detected, or sighted in
        the window seconds up to the frame), each with its labels counted and
        what was sighted in its window."""
        where: list[str] = []
        args: list[Any] = []
        if before is not None:
            where.append("f.at < ?")
            args.append(before)
        if label:
            where.append("(f.id IN (SELECT frame_id FROM detections WHERE label = ? COLLATE NOCASE) OR EXISTS "
                         f"(SELECT 1 FROM sightings s WHERE {IN_WINDOW} AND s.label = ? COLLATE NOCASE))")
            args += [label, window, label]
        sql = ("SELECT f.id, f.at, f.change, f.image, f.boxes FROM frames f"
               + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY f.at DESC LIMIT ?")
        with self._db() as db:
            rows = db.execute(sql, (*args, limit)).fetchall()
            ids = [r["id"] for r in rows]
            labels = self._detected(db, ids)
            sighted = self._sighted(db, ids, window)
        return [{**dict(row), "labels": labels.get(row["id"], {}), "sighted": sighted.get(row["id"], {})}
                for row in rows]

    @staticmethod
    def _sighting(row: sqlite3.Row) -> dict[str, Any]:
        out = {k: row[k] for k in row.keys() if k not in ("x1", "y1", "x2", "y2", "scores", "accepted")}
        return {**out, "accepted": bool(row["accepted"]), "box": [row["x1"], row["y1"], row["x2"], row["y2"]],
                "scores": json.loads(row["scores"])}

    def sightings(self, limit: int = 60, before: float | None = None, label: str | None = None,
                  accepted: bool = True) -> list[dict[str, Any]]:
        """The newest sightings (accepted, or the rejected ones), before a time, of a class."""
        where, args = ["accepted = ?"], [int(accepted)]
        if before is not None:
            where.append("start < ?")
            args.append(before)
        if label:
            where.append("label = ? COLLATE NOCASE")
            args.append(label)
        with self._db() as db:
            rows = db.execute(f"SELECT * FROM sightings WHERE {' AND '.join(where)} ORDER BY start DESC LIMIT ?",
                              (*args, limit)).fetchall()
        return [self._sighting(r) for r in rows]

    def sighting(self, sighting_id: int) -> dict[str, Any] | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM sightings WHERE id = ?", (sighting_id,)).fetchone()
        return self._sighting(row) if row else None

    def sighting_labels(self, since: float) -> list[dict[str, Any]]:
        """Every class sighted since a time: how many sightings, and when last."""
        with self._db() as db:
            rows = db.execute("SELECT label, COUNT(*) AS sightings, MAX(start) AS last FROM sightings "
                              "WHERE accepted = 1 AND start >= ? GROUP BY label ORDER BY sightings DESC, label",
                              (since,)).fetchall()
        return [dict(r) for r in rows]

    def labels(self, since: float, window: float = 60) -> list[dict[str, Any]]:
        """Every label seen since a time, detected in a frame or sighted in the
        window seconds up to it: in how many frames, and when last."""
        with self._db() as db:
            rows = db.execute(
                "SELECT label, COUNT(DISTINCT id) AS frames, MAX(at) AS last FROM ("
                "SELECT d.label, f.id, f.at FROM detections d JOIN frames f ON f.id = d.frame_id WHERE f.at >= ? "
                f"UNION ALL SELECT s.label, f.id, f.at FROM frames f JOIN sightings s ON {IN_WINDOW} WHERE f.at >= ?"
                ") GROUP BY label ORDER BY frames DESC, label",
                (since, window, since)).fetchall()
        return [dict(r) for r in rows]
