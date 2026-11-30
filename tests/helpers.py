"""Synthetic frames and a stand-in detector, so the tests need no camera and no model."""

from __future__ import annotations

import numpy as np

from lidless_watch.detect import Detection


def scene(brightness: int = 0, box: tuple[int, int, int, int] | None = None, seed: int = 1) -> np.ndarray:
    """A 1920x1080 'rooftop': a fixed textured background (the same for every
    seed), lit up or down by brightness, with a bright box drawn in if given,
    and a little per-frame sensor noise (from seed)."""
    rng = np.random.default_rng(7)
    base = rng.integers(40, 200, size=(27, 48, 3), dtype=np.uint8)
    frame = np.kron(base, np.ones((40, 40, 1), dtype=np.uint8)).astype(np.int16)
    frame += brightness
    if box:
        x1, y1, x2, y2 = box
        frame[y1:y2, x1:x2] = 250
    noise = np.random.default_rng(seed).integers(-4, 5, size=frame.shape)
    return np.clip(frame + noise, 0, 255).astype(np.uint8)


class FakeDetector:
    """Says there's a person and two birds in every frame."""

    def __init__(self):
        self.calls = 0

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        return [Detection("Person", 0.91, (100, 200, 300, 700)),
                Detection("Bird", 0.62, (1500, 100, 1540, 130)),
                Detection("Bird", 0.48, (1600, 120, 1630, 140))]
