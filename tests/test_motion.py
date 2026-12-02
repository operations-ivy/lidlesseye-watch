import numpy as np

from lidless_watch.motion import Motion, Tracker
from tests.helpers import config, scene

FPS = 5


def frames(n, thing=None, seed0=100):
    """n frames of the still scene with sensor noise; thing(i) gives the box
    of something dark drawn in frame i (or None)."""
    for i in range(n):
        frame = scene(seed=seed0 + i)
        if thing and (box := thing(i)) is not None:
            x1, y1, x2, y2 = box
            frame[y1:y2, x1:x2] = 10
        yield i / FPS, frame


def run(frame_source, **motion):
    zones = config().map(1920, 1080)
    m = Motion(zones, warmup=10, **motion)
    tracker = Tracker()
    found = []
    for at, frame in frame_source:
        found += tracker.update(at, frame, m(frame))
    return found + tracker.flush(), m, tracker


def test_a_plane_crossing_the_sky_is_a_candidate():
    # A 12x4 speck from x=300 to the right at 20 pixels a frame (100 px/s), from frame 20.
    plane = lambda i: (300 + 20 * (i - 20), 200, 312 + 20 * (i - 20), 204) if 20 <= i < 50 else None
    found, _, _ = run(frames(60, plane))
    assert len(found) == 1
    [track] = found
    assert track.zone.name == "sky"
    assert len(track.seen) >= 25
    assert track.straightness > 0.95
    assert 80 < track.speed < 120
    assert track.frame is not None and track.best is not None


def test_a_still_scene_with_noise_gives_nothing():
    found, _, tracker = run(frames(60))
    assert found == []


def test_something_swaying_in_place_is_not_a_candidate():
    # A branch tip in the ridge zone, back and forth over 10 pixels.
    branch = lambda i: (200 + 10 * (i % 2), 600, 230 + 10 * (i % 2), 620) if i >= 15 else None
    found, _, tracker = run(frames(60, branch))
    assert found == []
    assert tracker.dropped >= 1


def test_outside_the_zones_is_ignored():
    car = lambda i: (1000 + 20 * i, 900, 1060 + 20 * i, 930) if 15 <= i < 40 else None
    found, _, _ = run(frames(50, car))
    assert found == []


def test_the_whole_zone_changing_at_once_is_skipped():
    def flash(n):
        for at, frame in frames(n):
            if int(at * FPS) == 30:
                frame = frame.copy()
                frame[:540] = np.clip(frame[:540].astype(int) + 90, 0, 255).astype(np.uint8)
            yield at, frame
    found, m, _ = run(flash(40))
    assert found == []
    assert m.skipped >= 1


def test_the_dark_is_judged_more_strictly():
    dark = ((at, (frame // 8).astype(np.uint8)) for at, frame in frames(20))
    _, m, _ = run(dark)
    assert m.dark
