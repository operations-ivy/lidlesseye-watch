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


CONFIG = {
    "frame": [1920, 1080],
    "verify_min": 0.4,
    "classes": {
        "Airplane": {"target": True, "labels": ["Airplane", "Aircraft"], "prompts": ["an airplane"]},
        "Bird": {"target": True, "labels": ["Bird", "Sparrow"], "prompts": ["a bird"]},
        "Squirrel": {"target": True, "labels": ["Squirrel"], "prompts": ["a squirrel"]},
        "Sky": {"prompts": ["empty sky"]},
        "Branches": {"prompts": ["branches"]},
    },
    "zones": {
        # The top half is sky; a band along the bottom left is the ridge; the
        # rest (the bottom right) is in no zone.
        "sky": {"polygon": [[0, 0], [1920, 0], [1920, 540], [0, 540]], "classes": ["Airplane", "Bird"],
                "min_confidence": 0.25, "motion": True, "min_area": 4, "min_travel": 15},
        "ridge": {"polygon": [[0, 540], [960, 540], [960, 800], [0, 800]], "classes": ["Bird", "Squirrel"],
                  "min_confidence": 0.4, "motion": True, "min_area": 40, "min_travel": 40},
    },
}


def config():
    from lidless_watch.config import Config

    return Config.parse(CONFIG)


class FakeVerifier:
    """Gives each crop's first choice `sure` and shares the rest, unless told
    what to say: says maps a choice to its probability for every crop."""

    def __init__(self, says: dict[str, float] | None = None, sure: float = 0.8):
        self.says, self.sure = says, sure
        self.seen: list[tuple[int, tuple[str, ...]]] = []

    def __call__(self, crops, choices):
        self.seen.append((len(crops), tuple(choices)))
        if self.says is not None:
            row = {c: self.says.get(c, 0.0) for c in choices}
        else:
            rest = (1 - self.sure) / max(len(choices) - 1, 1)
            row = {c: (self.sure if i == 0 else rest) for i, c in enumerate(choices)}
        return [dict(row) for _ in crops]
