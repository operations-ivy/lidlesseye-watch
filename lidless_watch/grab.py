"""One frame from the camera's RTSP stream.

lidlesseye (a Pi Zero W) streams H.264 with a keyframe every 2 seconds, so the
first frames decoded after connecting can be grey smears until a keyframe
arrives: read for a few seconds and keep the last frame. A camera that's off
or away is None, not an error.
"""

from __future__ import annotations

import os
import time

import cv2
import numpy as np

# FFmpeg's options for OpenCV's capture: TCP (Wi-Fi drops UDP packets), and
# give up on a dead camera rather than hang.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
TIMEOUT_MS = 15_000
CAPTURE = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS]


def grab(stream: str, settle: float = 3.0) -> np.ndarray | None:
    """A BGR frame from stream, read settle seconds in; None if it didn't answer."""
    cap = cv2.VideoCapture(stream, cv2.CAP_FFMPEG, CAPTURE)
    try:
        if not cap.isOpened():
            return None
        frame = None
        until = time.monotonic() + settle
        while time.monotonic() < until:
            ok, got = cap.read()
            if not ok:
                break
            frame = got
        return frame
    finally:
        cap.release()
