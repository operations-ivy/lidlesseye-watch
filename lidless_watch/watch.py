"""The loop: every interval, a frame; if it differs enough from the last
processed one, detect, draw and keep it."""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import brick_observe
import cv2
import numpy as np

from . import change, metrics
from .detect import Detection, annotate
from .store import Store

log = brick_observe.get_logger(__name__)


@dataclass
class Settings:
    interval: float = 60  # seconds between frames
    threshold: float = 0.05  # share of the view that must change (change.py)
    noise: int = 24  # grey levels a cell must move to count
    keep_days: int = 30


class Watcher:
    def __init__(self, grab: Callable[[], np.ndarray | None], detect: Callable[[np.ndarray], list[Detection]],
                 store: Store, settings: Settings):
        self.grab, self.detect, self.store, self.settings = grab, detect, store, settings
        self.last: np.ndarray | None = None  # the last processed frame's signature
        if (path := store.latest_image()) is not None and (img := cv2.imread(str(path))) is not None:
            self.last = change.signature(img)  # a restart doesn't count as a change

    def step(self, now: float) -> str:
        """One frame: what became of it (processed, unchanged, unavailable or failed)."""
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

    @staticmethod
    def _count(outcome: str) -> str:
        metrics.FRAMES.labels(outcome).inc()
        return outcome

    def run(self, stop: threading.Event) -> None:
        """Frames on the interval's beat until stop is set; old days pruned hourly."""
        pruned = 0.0
        while not stop.is_set():
            now = time.time()
            self.step(now)
            if now - pruned > 3600:
                if gone := self.store.prune(self.settings.keep_days, now):
                    log.info("pruned old frames", frames=gone)
                pruned = now
            stop.wait(self.settings.interval - (time.time() % self.settings.interval))
