"""The watcher: moving things as they happen, and a snapshot a minute.

Two threads share the work (__main__.py starts them):

- The stream's thread (stream.py) hands every frame to Spotter, which finds
  the motion in the zones and tracks it (motion.py); a finished track worth a
  look goes on a queue.
- The worker owns the GPU. It takes candidates off the queue as they come and
  has the verifier name them (judge.py), keeping each as a sighting. Every
  interval it also takes the stream's newest frame and, if it differs enough
  from the last processed one, has the detector name what's in it, keeping
  what the zones allow and the verifier agrees with.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import brick_observe
import cv2
import numpy as np

from . import change, metrics
from .config import Config, ZoneMap
from .detect import Detection, annotate
from .judge import Verify, admit, draw, judge
from .motion import Motion, Track, Tracker
from .store import Store

log = brick_observe.get_logger(__name__)


@dataclass
class Settings:
    interval: float = 60  # seconds between snapshots
    threshold: float = 0.05  # share of the view that must change (change.py)
    noise: int = 24  # grey levels a cell must move to count
    keep_days: int = 30
    start_delay: float = 15  # seconds before the first snapshot: the stream takes a few to open


class Spotter:
    """Motion and tracks, frame by frame, on the stream's thread; candidates
    go on a queue for the worker. The zones are drawn when the first frame
    shows the stream's size."""

    def __init__(self, config: Config, candidates: queue.Queue[Track],
                 motion: Callable[[ZoneMap], Motion] = Motion, tracker: Tracker | None = None):
        self.config, self.candidates, self.make_motion = config, candidates, motion
        self.tracker = tracker or Tracker()
        self.motion: Motion | None = None

    def __call__(self, at: float, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        if self.motion is None or (self.motion.zones.width, self.motion.zones.height) != (width, height):
            self.motion = self.make_motion(self.config.map(width, height))
            self.tracker.flush()
        with metrics.MOTION_SECONDS.time():
            done = self.tracker.update(at, frame, self.motion(frame))
        self._hand_on(done)

    def gone(self) -> None:
        """The stream dropped: finish what's in flight, and learn the scene again after."""
        self._hand_on(self.tracker.flush())
        self.motion = None

    def _hand_on(self, done: list[Track]) -> None:
        for track in done:
            metrics.CANDIDATES.labels(track.zone.name).inc()
            try:
                self.candidates.put_nowait(track)
            except queue.Full:
                metrics.DROPPED.labels("busy").inc()


class Watcher:
    def __init__(self, grab: Callable[[], np.ndarray | None], detect: Callable[[np.ndarray], list[Detection]],
                 store: Store, settings: Settings, config: Config | None = None, verify: Verify | None = None,
                 candidates: queue.Queue[Track] | None = None):
        self.grab, self.detect, self.store, self.settings = grab, detect, store, settings
        self.config, self.verify = config, verify
        self.candidates: queue.Queue[Track] = candidates if candidates is not None else queue.Queue(maxsize=200)
        self.zones: ZoneMap | None = None
        self.last: np.ndarray | None = None  # the last processed frame's signature
        if (path := store.latest_image()) is not None and (img := cv2.imread(str(path))) is not None:
            self.last = change.signature(img)  # a restart doesn't count as a change

    def _zones(self, frame: np.ndarray) -> ZoneMap | None:
        if self.config is None:
            return None
        height, width = frame.shape[:2]
        if self.zones is None or (self.zones.width, self.zones.height) != (width, height):
            self.zones = self.config.map(width, height)
        return self.zones

    def step(self, now: float) -> str:
        """One snapshot: what became of it (processed, unchanged, unavailable or failed)."""
        frame = self.grab()
        if frame is None:
            log.info("camera didn't answer")
            return self._count("unavailable")
        metrics.LAST_TAKEN.set(now)
        sig = change.signature(frame)
        moved = 1.0 if self.last is None else change.changed(sig, self.last, self.settings.noise)
        metrics.CHANGE.set(moved)
        if moved < self.settings.threshold:
            return self._count("unchanged")
        try:
            with brick_observe.span("detect", change=round(moved, 3)), metrics.DETECT_SECONDS.time():
                found = self.detect(frame)
            if (zones := self._zones(frame)) is not None:
                found, dropped = admit(found, zones, self.verify, frame)
                for reason, n in dropped.items():
                    metrics.DROPPED.labels(reason).inc(n)
            frame_id = self.store.add(now, moved, frame, annotate(frame, found), found)
        except Exception:
            log.exception("processing a frame failed")
            return self._count("failed")
        self.last = sig
        counts = Counter(d.label for d in found)
        for label, n in counts.items():
            metrics.DETECTIONS.labels(label).inc(n)
        metrics.objects_in_view(counts)
        metrics.LAST_PROCESSED.set(now)
        log.info("frame processed", frame=frame_id, change=round(moved, 3), objects=dict(counts.most_common()))
        return self._count("processed")

    def sight(self, track: Track) -> str:
        """Name one candidate and keep it: what became of it (sighting, rejected, skipped or failed)."""
        if self.verify is None or track.frame is None or (zones := self._zones(track.frame)) is None:
            return "skipped"
        try:
            with metrics.VERIFY_SECONDS.time():
                sighting, picture = judge(track, zones, self.verify)
            drawn = draw(track.frame, sighting) if sighting.accepted else None
            sighting_id = self.store.add_sighting(sighting, picture, drawn)
        except Exception:
            log.exception("judging a candidate failed")
            return "failed"
        finally:
            track.frame = None  # 6 MB: let it go
        if not sighting.accepted:
            metrics.DROPPED.labels("verifier").inc()
            return "rejected"
        metrics.SIGHTINGS.labels(sighting.label).inc()
        log.info("sighting", id=sighting_id, label=sighting.label, probability=sighting.probability,
                 zone=sighting.zone, frames=sighting.frames, speed=sighting.speed,
                 straightness=sighting.straightness, contrast=sighting.contrast,
                 max_contrast=sighting.max_contrast)
        return "sighting"

    @staticmethod
    def _count(outcome: str) -> str:
        metrics.FRAMES.labels(outcome).inc()
        return outcome

    def run(self, stop: threading.Event) -> None:
        """Candidates as they come, a snapshot on each interval's beat, old
        days pruned hourly, until stop is set."""
        pruned = 0.0
        due = time.time() + self.settings.start_delay
        while not stop.is_set():
            wait = min(max(due - time.time(), 0.0), 1.0)
            try:
                track = self.candidates.get(timeout=wait)
            except queue.Empty:
                pass  # nothing moved: on to the snapshot, if it's due
            else:
                self.sight(track)
            now = time.time()
            if now < due:
                continue
            self.step(now)
            if now - pruned > 3600:
                if gone := self.store.prune(self.settings.keep_days, now):
                    log.info("pruned old frames", frames=gone)
                pruned = now
            due = now + self.settings.interval - (now % self.settings.interval)
