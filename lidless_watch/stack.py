"""Night frame stacking: at night, the minute snapshot is the average of the
last ten seconds or so of frames, not one frame (lidlesseye-watch#2).

The camera doesn't move, and at night it runs 16x gain (brick-cicd-config
#204), so each frame is mostly sensor noise over a dim, still scene. The
noise is random from frame to frame and the scene isn't, so an average keeps
the scene and loses the noise: about sqrt(n) less of it over n frames. Then
CLAHE (contrast-limited adaptive histogram equalisation, on the lightness
only) lifts the shadows. Anything moving smears, which suits the snapshot's
job (what's there) and isn't used for motion: the tracker still sees every
single frame (motion.py).

It runs on the stream's thread: every frame, it judges the light (a 96x54
thumbnail's mean grey level against `dark_below`, as motion.py judges its
zones) and, while it's dark, folds the frame into a running average
(exponential, weight 1/frames: one float image, not a buffer of frames).
By day it holds nothing, and the snapshot is the newest frame, unchanged.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from . import metrics
from .stream import open_capture

THUMB = (96, 54)  # the thumbnail the light is judged on (motion.py judges its zones)


class NightStack:
    """add(at, frame) for every frame (the stream's thread); grab() for the
    snapshot (the worker's): the averaged, lifted frame at night once at least
    `frames` have gone in, else latest()."""

    def __init__(self, latest: Callable[[], np.ndarray | None], frames: int = 50, dark_below: float = 40,
                 clahe: float = 2.0, max_age: float = 10.0):
        """latest: the stream's newest frame; frames: about how many go into the
        average; dark_below: night under this mean grey level; clahe: CLAHE's clip
        limit (0: no lift); max_age: seconds before an unfed stack is stale."""
        self.latest = latest
        self.frames = frames
        self.dark_below = dark_below
        self.max_age = max_age
        self.clahe = cv2.createCLAHE(clipLimit=clahe, tileGridSize=(8, 8)) if clahe > 0 else None
        self._lock = threading.Lock()
        self._sum: np.ndarray | None = None  # the running average, float32
        self._count = 0  # frames folded in since it got dark
        self._at = 0.0  # when the last one was

    def dark(self, frame: np.ndarray) -> bool:
        small = cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA)
        return float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()) < self.dark_below

    def add(self, at: float, frame: np.ndarray) -> None:
        if self.frames <= 1 or not self.dark(frame):
            self.reset()  # daylight: nothing held
            return
        with self._lock:
            if self._sum is None or self._sum.shape != frame.shape:
                self._sum, self._count = frame.astype(np.float32), 1
            else:
                cv2.accumulateWeighted(frame, self._sum, 1.0 / self.frames)
                self._count += 1
            self._at = at

    def reset(self) -> None:
        """Daylight, or the stream dropped: start again from the next dark frame."""
        with self._lock:
            self._sum, self._count = None, 0

    def grab(self, now: float | None = None) -> np.ndarray | None:
        """now: the time (the stream's frames carry time.time()), for tests."""
        now = time.time() if now is None else now
        with self._lock:
            ready = (self._sum is not None and self._count >= self.frames
                     and now - self._at <= self.max_age)
            stacked = self._sum.round().astype(np.uint8) if ready else None
            count = self._count
        if stacked is None:
            metrics.NIGHT_STACK.set(0)
            return self.latest()
        metrics.NIGHT_STACK.set(count)
        return self.lift(stacked)

    def lift(self, frame: np.ndarray) -> np.ndarray:
        """CLAHE on the lightness: the shadows up, the colours as they were."""
        if self.clahe is None:
            return frame
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def noise(frame: np.ndarray) -> float:
    """The frame's grain: the grey level's spread around a blurred copy of
    itself (fine detail and noise; at night, mostly noise)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.std(gray - cv2.GaussianBlur(gray, (5, 5), 0)))


def main(out: str, seconds: float = 15.0) -> None:
    """Read the stream for seconds and write out/single.jpg (its last frame),
    out/stacked.jpg (them all averaged and lifted, as a night snapshot is) and
    out/stacked-raw.jpg (not lifted), and print each one's grain."""
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    cap = open_capture(os.environ.get("STREAM", "rtsp://lidlesseye:8554/cam"))
    try:
        ok, last = cap.read()
        if not ok or last is None:
            raise SystemExit("no frames from the stream")
        total, n = last.astype(np.float64), 1  # one float buffer, summed in place
        until = time.time() + seconds
        while time.time() < until:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            total += frame
            n += 1
            last = frame
    finally:
        cap.release()
    stacked = (total / n).round().astype(np.uint8)
    night = NightStack(lambda: None)
    lifted = night.lift(stacked)
    for name, img in (("single", last), ("stacked-raw", stacked), ("stacked", lifted)):
        cv2.imwrite(str(folder / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{n} frames; dark: {night.dark(last)}; grain: single {noise(last):.2f}, "
          f"stacked {noise(stacked):.2f}, lifted {noise(lifted):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m lidless_watch.stack",
                                     description="A single frame and a stacked one, side by side (run it in the pod at night).")
    parser.add_argument("out", help="the folder to write single.jpg, stacked.jpg and stacked-raw.jpg to")
    parser.add_argument("seconds", nargs="?", type=float, default=15.0, help="how long to read the stream (15)")
    args = parser.parse_args()
    main(args.out, args.seconds)
