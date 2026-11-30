import time

from prometheus_client import REGISTRY

from lidless_watch.store import Store
from lidless_watch.watch import Settings, Watcher
from tests.helpers import FakeDetector, scene


class Camera:
    """Hands out the frames it's given, then None (the camera went away)."""

    def __init__(self, *frames):
        self.frames = list(frames)

    def __call__(self):
        return self.frames.pop(0) if self.frames else None


def watcher(tmp_path, camera, detector=None):
    return Watcher(camera, detector or FakeDetector(), Store(tmp_path), Settings(threshold=0.05, noise=24))


def test_only_changed_frames_are_processed(tmp_path):
    detector = FakeDetector()
    w = watcher(tmp_path, Camera(scene(seed=1), scene(seed=2), scene(box=(800, 300, 1100, 800)), None), detector)
    now = time.time()
    assert [w.step(now + i) for i in range(4)] == ["processed", "unchanged", "processed", "unavailable"]
    assert detector.calls == 2
    assert len(w.store.frames()) == 2


def test_a_restart_compares_with_the_last_kept_frame(tmp_path):
    watcher(tmp_path, Camera(scene(seed=1))).step(time.time())
    again = watcher(tmp_path, Camera(scene(seed=3)))
    assert again.step(time.time()) == "unchanged"


def test_a_failed_detection_is_counted_and_the_frame_retried(tmp_path):
    def broken(frame):
        raise RuntimeError("CUDA out of memory")

    w = watcher(tmp_path, Camera(scene(), scene(seed=2)), broken)
    assert w.step(time.time()) == "failed"
    w.detect = FakeDetector()
    assert w.step(time.time()) == "processed"  # still a change: the failed one wasn't kept


def test_metrics_show_whats_in_view(tmp_path):
    w = watcher(tmp_path, Camera(scene(), scene(box=(800, 300, 1100, 800))))
    w.step(time.time())
    assert REGISTRY.get_sample_value("lidless_watch_objects", {"label": "Bird"}) == 2
    w.detect = lambda frame: []
    w.step(time.time())
    assert REGISTRY.get_sample_value("lidless_watch_objects", {"label": "Bird"}) is None
