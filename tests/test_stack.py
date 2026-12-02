import numpy as np
import pytest

from lidless_watch import stack
from lidless_watch.stack import NightStack

NOW = 1e9


def night(seed: int, level: int = 18, grain: int = 14) -> np.ndarray:
    """A dim, still 1080p 'rooftop' (the same for every seed) under heavy
    sensor noise (different for every seed), as at 16x gain."""
    base = np.random.default_rng(7).integers(0, 12, size=(27, 48, 3))
    scene = np.kron(base, np.ones((40, 40, 1))) + level
    noise = np.random.default_rng(seed).normal(0, grain, size=scene.shape)
    return np.clip(scene + noise, 0, 255).astype(np.uint8)


def day(seed: int) -> np.ndarray:
    return np.full((1080, 1920, 3), 140, np.uint8) + np.uint8(seed % 3)


class Camera:
    """The stream as the stack sees it: frames go in with their times, and
    latest() is the newest."""

    def __init__(self, frames: int = 20, clahe: float = 0):  # the stacking alone, unless a test asks
        self.newest: np.ndarray | None = None
        self.stack = NightStack(lambda: self.newest, frames=frames, clahe=clahe)

    def feed(self, frames, start: float = NOW) -> None:
        for i, f in enumerate(frames):
            self.newest = f
            self.stack.add(start + i * 0.2, f)


def test_by_day_the_snapshot_is_the_newest_frame_untouched():
    cam = Camera()
    cam.feed(day(i) for i in range(30))
    assert cam.stack.grab(NOW + 10) is cam.newest


def test_at_night_the_stack_has_far_less_grain_than_one_frame():
    cam = Camera(frames=20)
    cam.feed(night(i) for i in range(60))
    got = cam.stack.grab(NOW + 12)
    assert got is not cam.newest
    # An exponential average over ~20 frames: roughly sqrt(2*20 - 1) ~ 6x less noise.
    assert stack.noise(got) < stack.noise(cam.newest) / 3


def test_until_enough_frames_are_in_the_snapshot_is_the_newest():
    cam = Camera(frames=20)
    cam.feed(night(i) for i in range(10))
    assert cam.stack.grab(NOW + 2) is cam.newest


def test_daylight_starts_the_stack_again():
    cam = Camera(frames=20)
    cam.feed(night(i) for i in range(30))
    cam.feed([day(0)], start=NOW + 6)
    cam.feed((night(100 + i) for i in range(5)), start=NOW + 6.2)
    assert cam.stack.grab(NOW + 7.2) is cam.newest  # five dark frames since daylight: not enough yet


def test_a_dropped_stream_starts_the_stack_again():
    cam = Camera(frames=20)
    cam.feed(night(i) for i in range(30))
    cam.stack.reset()
    assert cam.stack.grab(NOW + 6) is cam.newest


def test_a_stale_stack_isnt_used():
    cam = Camera(frames=20)
    cam.feed(night(i) for i in range(30))
    assert cam.stack.grab(NOW + 300) is cam.newest  # the stream stalled minutes ago


@pytest.mark.parametrize("frames", [0, 1])
def test_stacking_off_means_always_the_newest(frames):
    cam = Camera(frames=frames)
    cam.feed(night(i) for i in range(30))
    assert cam.stack.grab(NOW + 6) is cam.newest


def test_lifting_brings_the_shadows_up_and_keeps_the_size():
    frame = night(1)
    lifted = NightStack(lambda: None, clahe=2.0).lift(frame)
    assert lifted.shape == frame.shape and lifted.dtype == np.uint8
    assert lifted.mean() > frame.mean()
