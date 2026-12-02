import threading

from lidless_watch.stream import Stream
from tests.helpers import scene


class FakeCapture:
    """Opens (or not), gives its frames, then fails like a dropped stream."""

    def __init__(self, frames, opened=True):
        self.frames, self.opened, self.released = list(frames), opened, False

    def isOpened(self):
        return self.opened

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        self.released = True


def test_every_frame_goes_on_and_a_drop_is_reported():
    stop = threading.Event()
    seen, gone, opened = [], [], []
    captures = [FakeCapture([], opened=False), FakeCapture([scene(seed=1), scene(seed=2)])]

    def capture(url):
        if not captures:
            stop.set()
            return FakeCapture([], opened=False)
        opened.append(captures[0])
        return captures.pop(0)

    stream = Stream("rtsp://camera", lambda at, frame: seen.append(at), lambda: gone.append(1), capture, retry=0)
    stream.run(stop)
    assert len(seen) == 2
    assert len(gone) == 3  # the camera off, the stream dropping, and the last try as it stopped
    assert all(c.released for c in opened)
    assert stream.latest() is not None
    assert stream.latest(max_age=-1) is None


def test_a_failing_frame_handler_doesnt_stop_the_stream():
    stop = threading.Event()
    calls = []

    def boom(at, frame):
        calls.append(at)
        raise RuntimeError("motion broke")

    caps = [FakeCapture([scene(), scene()])]
    stream = Stream("rtsp://camera", boom, stop.set, lambda url: caps.pop(0) if caps else FakeCapture([], False),
                    retry=0)
    stream.run(stop)
    assert len(calls) == 2
