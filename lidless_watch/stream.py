"""The camera's RTSP stream, read without a break.

lidlesseye (a Pi Zero W) streams 1080p H.264 at 5 fps, 2 Mbit/s, with a
keyframe every 2 seconds, whether or not anyone reads it. One thread reads it
all the time: each frame goes to the motion detector as it comes (motion.py),
and the newest is kept for the minute snapshots. When the camera goes away the
reader says so (the tracks in flight are finished) and tries again every few
seconds; that's not an error.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable

import brick_observe
import cv2
import numpy as np

from . import metrics

log = brick_observe.get_logger(__name__)

# FFmpeg's options for OpenCV's capture: TCP (Wi-Fi drops UDP packets), and
# give up on a dead camera rather than hang.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
TIMEOUT_MS = 15_000
CAPTURE = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS]


def open_capture(url: str) -> cv2.VideoCapture:
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, CAPTURE)


class Stream:
    """Reads url in run() until stopped; on_frame(at, frame) for every frame,
    on_gone() when the stream drops."""

    def __init__(self, url: str, on_frame: Callable[[float, np.ndarray], None], on_gone: Callable[[], None],
                 capture: Callable[[str], cv2.VideoCapture] = open_capture, retry: float = 5.0):
        self.url, self.on_frame, self.on_gone, self.capture, self.retry = url, on_frame, on_gone, capture, retry
        self._latest: tuple[float, np.ndarray] | None = None
        self._lock = threading.Lock()

    def latest(self, max_age: float = 10.0) -> np.ndarray | None:
        """The newest frame, if it's at most max_age seconds old."""
        with self._lock:
            got = self._latest
        return got[1] if got is not None and time.time() - got[0] <= max_age else None

    def run(self, stop: threading.Event) -> None:
        while not stop.is_set():
            cap = self.capture(self.url)
            try:
                if cap.isOpened():
                    metrics.STREAM_UP.set(1)
                    log.info("stream open")
                    self._read(cap, stop)
            finally:
                cap.release()
                metrics.STREAM_UP.set(0)
            self.on_gone()
            if not stop.is_set():
                log.info("stream gone, trying again", seconds=self.retry)
                stop.wait(self.retry)

    def _read(self, cap: cv2.VideoCapture, stop: threading.Event) -> None:
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                return
            at = time.time()
            with self._lock:
                self._latest = (at, frame)
            metrics.STREAM_FRAMES.inc()
            try:
                self.on_frame(at, frame)
            except Exception:
                log.exception("a frame's motion failed")
