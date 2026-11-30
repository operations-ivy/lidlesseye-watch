"""Has the view changed enough to look at again?

A frame is shrunk to a small grayscale thumbnail and blurred (its signature),
so sensor noise and a few moving leaves wash out. Two signatures are compared
cell by cell after taking out their median difference, so the whole picture
getting lighter or darker (a cloud, the camera's exposure) doesn't count; what
counts is the share of cells that moved more than `noise` grey levels.
"""

from __future__ import annotations

import cv2
import numpy as np

SIZE = (96, 54)  # 16:9, about 5,000 cells: a person on the roof is several


def signature(frame: np.ndarray) -> np.ndarray:
    """A BGR frame's small blurred grayscale thumbnail."""
    small = cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0).astype(np.int16)


def changed(a: np.ndarray, b: np.ndarray, noise: int) -> float:
    """The share (0 to 1) of cells that differ by more than noise grey levels,
    once the overall brightness shift is taken out."""
    diff = a - b
    diff -= np.int16(np.median(diff))
    return float(np.mean(np.abs(diff) > noise))
