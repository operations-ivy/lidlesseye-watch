"""Moving things: background subtraction on every frame, and tracks across frames.

The stream runs at 5 fps. Each frame is cut to the motion zones' bounding
rectangle, shrunk by `scale`, grayed and given to OpenCV's MOG2 background
model, which learns the still scene (and the slow drift of light and clouds)
and marks the pixels that don't fit it. Only pixels inside a motion zone
count. A frame where much of a zone moves at once (the exposure stepping, a
keyframe, a gust through the whole tree) is skipped for that zone.

The moving pixels are joined into blobs; blobs are chained into tracks by
nearest distance to where each track was heading. A track ends when it isn't
seen for a few frames (or after a minute). A finished track that was seen in
enough frames and travelled far enough (a branch sways in place; a bird or a
plane goes somewhere) is a candidate, handed on with the frame where it was
biggest.

Each blob's contrast is how far its pixels stand out from the background the
model has learned (the most, in grey levels at the motion scale). It's kept
with each sighting, to learn what the empty crops have in common
(lidlesseye-watch#13); it doesn't yet change what's judged.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Zone, ZoneMap

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Blob:
    box: Box  # frame pixels
    area: int  # frame pixels
    zone: Zone
    contrast: float = 0.0  # grey levels its pixels stand out from the background, at most

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


class Motion:
    """Blobs of motion in each frame, inside the motion zones."""

    def __init__(self, zones: ZoneMap, scale: float = 0.5, history: int = 300, var_threshold: float = 25,
                 dark_var_threshold: float = 50, dark_below: float = 40, max_share: float = 0.03, warmup: int = 25,
                 clean: int = 2):
        self.zones, self.scale, self.max_share = zones, scale, max_share
        # The night's 16x gain makes every pixel noisy, so in the dark (the
        # zones' mean grey level below dark_below) a pixel must stray further.
        self.thresholds = (var_threshold, dark_var_threshold)
        self.dark_below = dark_below
        self.dark = False
        # Opening with this square erases specks smaller than it: the sensor's
        # noise, worst at night, is single pixels.
        self.clean = np.ones((clean, clean), np.uint8) if clean > 1 else None
        self.watched = [z for z in zones.config.zones if z.motion]
        full = zones.mask(self.watched)
        if not full.any():
            raise ValueError("no zone has motion: true")
        ys, xs = np.nonzero(full)
        self.roi = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        x1, y1, x2, y2 = self.roi
        self.size = (max(round((x2 - x1) * scale), 1), max(round((y2 - y1) * scale), 1))
        small = cv2.resize(zones.labels[y1:y2, x1:x2], self.size, interpolation=cv2.INTER_NEAREST)
        self.zone_ids = {zones.config.zones.index(z) + 1: z for z in self.watched}
        self.small_labels = np.where(np.isin(small, list(self.zone_ids)), small, 0).astype(np.uint8)
        self.zone_masks = {i: self.small_labels == i for i in self.zone_ids}
        self.zone_pixels = {i: int(np.count_nonzero(m)) for i, m in self.zone_masks.items()}
        self.model = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold,
                                                        detectShadows=False)
        self.warmup = warmup  # frames to learn the scene before reporting anything
        self.seen = 0
        self.skipped = 0  # zone-frames skipped for moving all at once, since the start

    def __call__(self, frame: np.ndarray) -> list[Blob]:
        x1, y1, x2, y2 = self.roi
        small = cv2.resize(frame[y1:y2, x1:x2], self.size, interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        dark = float(gray[self.small_labels > 0].mean()) < self.dark_below
        if dark != self.dark:
            self.dark = dark
            self.model.setVarThreshold(self.thresholds[dark])
        moving = self.model.apply(gray)
        self.seen += 1
        if self.seen <= self.warmup:
            return []
        moving[self.small_labels == 0] = 0
        for i, inside in self.zone_masks.items():
            if np.count_nonzero(moving[inside]) > self.max_share * self.zone_pixels[i]:
                moving[inside] = 0
                self.skipped += 1
        if self.clean is not None:
            moving = cv2.morphologyEx(moving, cv2.MORPH_OPEN, self.clean)
        moving = cv2.dilate(moving, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(moving, connectivity=8)
        if count < 2:
            return []
        diff = cv2.absdiff(gray, self.model.getBackgroundImage())
        blobs = []
        s = self.scale
        for k, (left, top, width, height, area) in enumerate(stats[1:count], start=1):
            box = (x1 + int(left / s), y1 + int(top / s), x1 + math.ceil((left + width) / s),
                   y1 + math.ceil((top + height) / s))
            blob_area = int(area / (s * s))
            zone = self.zones.zone_at((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            if zone is not None and zone.motion and zone.min_area <= blob_area <= zone.max_area:
                rows, cols = slice(top, top + height), slice(left, left + width)
                contrast = float(diff[rows, cols][labels[rows, cols] == k].max())
                blobs.append(Blob(box, blob_area, zone, contrast))
        return blobs


@dataclass
class Sighted:
    """One sighting of a track's thing: when, where, how big, how clear."""

    at: float
    box: Box
    area: int
    zone: Zone
    contrast: float = 0.0

    @classmethod
    def of(cls, at: float, blob: Blob) -> Sighted:
        return cls(at, blob.box, blob.area, blob.zone, blob.contrast)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass
class Track:
    id: int
    seen: list[Sighted] = field(default_factory=list)
    best: Sighted | None = None  # where it was biggest
    frame: np.ndarray | None = None  # the frame of best
    missed: int = 0

    def add(self, s: Sighted, frame: np.ndarray) -> None:
        self.seen.append(s)
        self.missed = 0
        if self.best is None or s.area > self.best.area:
            self.best, self.frame = s, frame

    @property
    def zone(self) -> Zone:
        if self.best is None:
            raise ValueError(f"track {self.id} has no sightings")
        return self.best.zone

    @property
    def contrast(self) -> float:
        """Grey levels it stood out by, where it was clearest."""
        return max(s.contrast for s in self.seen)

    @property
    def start(self) -> float:
        return self.seen[0].at

    @property
    def end(self) -> float:
        return self.seen[-1].at

    @property
    def travel(self) -> float:
        """Pixels from where it was first seen to where it was last seen."""
        (ax, ay), (bx, by) = self.seen[0].center, self.seen[-1].center
        return math.hypot(bx - ax, by - ay)

    @property
    def path(self) -> float:
        """Pixels along the whole path."""
        return sum(math.hypot(b.center[0] - a.center[0], b.center[1] - a.center[1])
                   for a, b in itertools.pairwise(self.seen))

    @property
    def straightness(self) -> float:
        """1 for a straight line (a plane), lower for a wandering path (a bird)."""
        path = self.path
        return self.travel / path if path else 0.0

    @property
    def speed(self) -> float:
        """Pixels a second, first to last."""
        return self.travel / (self.end - self.start) if self.end > self.start else 0.0

    def heading(self, at: float) -> tuple[float, float]:
        """Where it would be at a time, going on as it went over its last two sightings."""
        x, y = self.seen[-1].center
        if len(self.seen) < 2:
            return x, y
        a, b = self.seen[-2], self.seen[-1]
        dt = b.at - a.at
        if dt <= 0:
            return x, y
        k = (at - b.at) / dt
        return x + (b.center[0] - a.center[0]) * k, y + (b.center[1] - a.center[1]) * k


class Tracker:
    """Chains each frame's blobs into tracks; gives back the finished tracks
    that are candidates."""

    def __init__(self, gate: float = 120, max_missed: int = 3, min_frames: int = 4, max_seconds: float = 60,
                 max_tracks: int = 60):
        self.gate = gate  # frame pixels: farther from a track's heading, a blob starts its own
        self.max_missed = max_missed  # frames a track may go unseen
        self.min_frames = min_frames
        self.max_seconds = max_seconds
        self.max_tracks = max_tracks  # beyond this, new blobs are ignored (a storm of noise)
        self.tracks: list[Track] = []
        self.ids = itertools.count(1)
        self.dropped = 0  # finished tracks that weren't candidates

    def update(self, at: float, frame: np.ndarray, blobs: list[Blob]) -> list[Track]:
        pairs = []
        for ti, track in enumerate(self.tracks):
            hx, hy = track.heading(at)
            for bi, blob in enumerate(blobs):
                cx, cy = blob.center
                size = max(blob.box[2] - blob.box[0], blob.box[3] - blob.box[1])
                if (d := math.hypot(cx - hx, cy - hy)) <= max(self.gate, 2 * size):
                    pairs.append((d, ti, bi))
        matched_tracks: set[int] = set()
        matched_blobs: set[int] = set()
        for _, ti, bi in sorted(pairs):
            if ti in matched_tracks or bi in matched_blobs:
                continue
            matched_tracks.add(ti)
            matched_blobs.add(bi)
            b = blobs[bi]
            self.tracks[ti].add(Sighted.of(at, b), frame)
        for ti, track in enumerate(self.tracks):
            if ti not in matched_tracks:
                track.missed += 1
        for bi, b in enumerate(blobs):
            if bi not in matched_blobs and len(self.tracks) < self.max_tracks:
                track = Track(next(self.ids))
                track.add(Sighted.of(at, b), frame)
                self.tracks.append(track)
        return self._finish(lambda t: t.missed > self.max_missed or at - t.start > self.max_seconds)

    def flush(self) -> list[Track]:
        """Finish every track (the stream dropped)."""
        return self._finish(lambda t: True)

    def _finish(self, done: Callable[[Track], bool]) -> list[Track]:
        finished: list[Track] = []
        going: list[Track] = []
        for t in self.tracks:
            (finished if done(t) else going).append(t)
        self.tracks = going
        candidates = [t for t in finished if len(t.seen) >= self.min_frames and t.travel >= t.zone.min_travel]
        self.dropped += len(finished) - len(candidates)
        return candidates
