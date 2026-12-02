import numpy as np

from lidless_watch.motion import Motion, Tracker
from tests.helpers import config, frames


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
    def plane(i):
        if 20 <= i < 50:
            x = 300 + 20 * (i - 20)
            return x, 200, x + 12, 204
        return None

    found, _, _ = run(frames(60, plane))
    assert len(found) == 1
    [track] = found
    assert track.zone.name == "sky"
    assert len(track.seen) >= 25
    assert track.straightness > 0.95
    assert 80 < track.speed < 120
    assert track.frame is not None and track.best is not None


def test_a_still_scene_with_noise_gives_nothing():
    found, _, _ = run(frames(60))
    assert found == []


def test_something_swaying_in_place_is_not_a_candidate():
    # A branch tip in the ridge zone, back and forth over 10 pixels.
    def branch(i):
        if i >= 15:
            x = 200 + 10 * (i % 2)
            return x, 600, x + 30, 620
        return None

    found, _, tracker = run(frames(60, branch))
    assert found == []
    assert tracker.dropped >= 1


def test_outside_the_zones_is_ignored():
    def car(i):
        if 15 <= i < 40:
            x = 1000 + 20 * i
            return x, 900, x + 60, 930
        return None

    found, _, _ = run(frames(50, car))
    assert found == []


def test_the_whole_zone_changing_at_once_is_skipped():
    def flash(n):
        for i, (at, frame) in enumerate(frames(n)):
            if i == 30:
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


def test_a_blob_knows_how_far_it_stands_out():
    def plane(i):
        if 20 <= i < 40:
            x = 300 + 20 * (i - 20)
            return x, 200, x + 12, 204
        return None

    found, _, _ = run(frames(50, plane))
    [track] = found
    # drawn at grey 10 on a background of 40 to 200: it stands out by tens of levels, the noise by a few
    assert all(s.contrast > 25 for s in track.seen)
    assert track.contrast == max(s.contrast for s in track.seen)
