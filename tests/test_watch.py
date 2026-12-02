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


def test_a_snapshot_keeps_only_what_the_zones_and_verifier_allow(tmp_path):
    from tests.helpers import FakeVerifier, config

    # FakeDetector: a Person (not a class) and two Birds in the sky; the verifier agrees they're birds.
    w = Watcher(Camera(scene()), FakeDetector(), Store(tmp_path), Settings(), config(), FakeVerifier({"Bird": 0.9}))
    assert w.step(time.time()) == "processed"
    [frame] = w.store.frames()
    assert frame["labels"] == {"Bird": 2}
    assert REGISTRY.get_sample_value("lidless_watch_dropped_total", {"reason": "class"}) >= 1


def test_a_candidate_becomes_a_sighting_or_a_rejection(tmp_path):
    import queue

    from lidless_watch.watch import Spotter
    from tests.helpers import FakeVerifier, config
    from tests.test_motion import frames

    candidates = queue.Queue()
    spotter = Spotter(config(), candidates)
    plane = lambda i: (300 + 20 * (i - 30), 200, 312 + 20 * (i - 30), 204) if 30 <= i < 50 else None
    for at, frame in frames(60, plane):
        spotter(at, frame)
    spotter.gone()
    assert candidates.qsize() == 1
    track = candidates.get()
    w = Watcher(Camera(), FakeDetector(), Store(tmp_path), Settings(), config(), FakeVerifier({"Airplane": 0.9}))
    assert w.sight(track) == "sighting"
    assert track.frame is None  # let go once judged
    [s] = w.store.sightings()
    assert s["label"] == "Airplane" and s["image"].endswith(".sighting.jpg")
    w.verify = FakeVerifier({"Sky": 0.9})
    track.frame = scene()
    assert w.sight(track) == "rejected"
    assert len(w.store.sightings(accepted=False)) == 1


def test_candidates_dont_hold_up_the_snapshots(tmp_path):
    import queue
    import threading

    from tests.helpers import FakeVerifier, config
    from tests.test_judge import track

    candidates = queue.Queue()
    for _ in range(50):
        candidates.put(track())
    stop = threading.Event()
    shots = []

    class Counting(Camera):
        def __call__(self):
            shots.append(1)
            stop.set()
            return None

    w = Watcher(Counting(), FakeDetector(), Store(tmp_path), Settings(interval=60, start_delay=0), config(),
                FakeVerifier({"Bird": 0.9}), candidates)
    t = threading.Thread(target=w.run, args=(stop,))
    t.start()
    t.join(30)
    assert shots and not t.is_alive()
