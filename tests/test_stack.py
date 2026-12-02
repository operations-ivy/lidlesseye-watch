import numpy as np
import pytest

from lidless_watch import stack
from lidless_watch.stack import NightStack


def night(seed: int, level: int = 18, grain: int = 14) -> np.ndarray:
    """A dim, still 1080p 'rooftop' (the same for every seed) under heavy
    sensor noise (different for every seed), as at 16x gain."""
    base = np.random.default_rng(7).integers(0, 12, size=(27, 48, 3))
    scene = np.kron(base, np.ones((40, 40, 1))) + level
    noise = np.random.default_rng(seed).normal(0, grain, size=scene.shape)
    return np.clip(scene + noise, 0, 255).astype(np.uint8)


def day(seed: int) -> np.ndarray:
    return np.full((1080, 1920, 3), 140, np.uint8) + np.uint8(seed % 3)


@pytest.fixture
def latest():
    """The stream's newest frame, as a list holding it (set by each test)."""
    return []


def stacker(latest, **kw) -> NightStack:
    kw.setdefault("clahe", 0)  # the stacking alone, unless a test asks
    return NightStack(lambda: latest[-1] if latest else None, frames=kw.pop("frames", 20), **kw)


def feed(s: NightStack, latest: list, frames, now: float = 1e9) -> None:
    for i, f in enumerate(frames):
        latest.append(f)
        s.add(now + i * 0.2, f)


def test_by_day_the_snapshot_is_the_newest_frame_untouched(latest, monkeypatch):
    s = stacker(latest)
    feed(s, latest, [day(i) for i in range(30)])
    assert s.grab() is latest[-1]


def test_at_night_the_stack_has_far_less_grain_than_one_frame(latest, monkeypatch):
    monkeypatch.setattr(stack.time, "time", lambda: 1e9 + 10)
    s = stacker(latest, frames=20)
    feed(s, latest, [night(i) for i in range(60)])
    got = s.grab()
    assert got is not latest[-1]
    # An exponential average over ~20 frames: roughly sqrt(2*20 - 1) ~ 6x less noise.
    assert stack.noise(got) < stack.noise(latest[-1]) / 3


def test_until_enough_frames_are_in_the_snapshot_is_the_newest(latest, monkeypatch):
    monkeypatch.setattr(stack.time, "time", lambda: 1e9 + 10)
    s = stacker(latest, frames=20)
    feed(s, latest, [night(i) for i in range(10)])
    assert s.grab() is latest[-1]


def test_dawn_and_a_dropped_stream_start_the_stack_again(latest, monkeypatch):
    monkeypatch.setattr(stack.time, "time", lambda: 1e9 + 30)
    s = stacker(latest, frames=20)
    feed(s, latest, [night(i) for i in range(30)])
    feed(s, latest, [day(0)], now=1e9 + 29)
    feed(s, latest, [night(100 + i) for i in range(5)], now=1e9 + 29.5)
    assert s.grab() is latest[-1]  # five dark frames since daylight: not enough yet
    feed(s, latest, [night(200 + i) for i in range(25)], now=1e9 + 25)
    s.reset()  # the stream dropped
    assert s.grab() is latest[-1]


def test_a_stale_stack_isnt_used(latest, monkeypatch):
    s = stacker(latest, frames=20)
    feed(s, latest, [night(i) for i in range(30)], now=1e9)
    monkeypatch.setattr(stack.time, "time", lambda: 1e9 + 300)  # the stream stalled five minutes ago
    assert s.grab() is latest[-1]


def test_lifting_brings_the_shadows_up_and_keeps_the_size(latest):
    frame = night(1)
    lifted = NightStack(lambda: None, clahe=2.0).lift(frame)
    assert lifted.shape == frame.shape and lifted.dtype == np.uint8
    assert lifted.mean() > frame.mean()


def test_stacking_off_means_always_the_newest(latest, monkeypatch):
    monkeypatch.setattr(stack.time, "time", lambda: 1e9 + 10)
    s = stacker(latest, frames=0)
    feed(s, latest, [night(i) for i in range(30)])
    assert s.grab() is latest[-1]
