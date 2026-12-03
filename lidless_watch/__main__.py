"""python -m lidless_watch: the stream, the worker and the page.

Settings from the environment (k8s_config/watch-deployment.yaml):

    STREAM      the camera's RTSP stream (rtsp://lidlesseye:8554/cam)
    CONFIG      the zones and classes (/config/watch.yaml; config.py)
    DATA        where frames, sightings and watch.db are kept (/data)
    WEIGHTS     the detector (/models/yolov8x-oiv7.pt, in the image)
    CLIP_WEIGHTS    the verifier (/models/clip-vit-l-14-laion2b.bin, in the image)
    INTERVAL    seconds between snapshots (60)
    THRESHOLD   share of the view that must change to process a snapshot (0.05)
    NOISE       grey levels a cell must move to count as changed (24)
    MIN_CONFIDENCE  the detector's floor, before the zones' own (0.25)
    IMAGE_SIZE  the long side the model sees (1280)
    TILE        also look at tiles this many pixels square (640; 0: off)
    TILE_OVERLAP    pixels neighbouring tiles share at least (160)
    TILE_IMAGE_SIZE the side the model sees a tile at (1280)
    MOTION_SCALE    the motion detector works on frames shrunk by this (0.5)
    MOTION_VAR      how far a pixel must stray from the background, by day (25)
    MOTION_DARK_VAR the same in the dark (50)
    NIGHT_STACK     at night, the snapshot averages about this many frames (50, ~10 s; 0: off)
    NIGHT_BELOW     it's night below this mean grey level (40, as motion.py's dark)
    NIGHT_CLAHE     how hard the stacked frame's shadows are lifted (2.0; 0: not at all)
    KEEP_DAYS   days of frames and sightings kept (30)
    PORT        the page's port (8080)
"""

from __future__ import annotations

import os
import queue
import threading
from functools import partial
from pathlib import Path

import brick_observe
import numpy as np

from .config import Config
from .motion import Motion
from .stack import NightStack
from .store import Store
from .stream import Stream
from .watch import Settings, Spotter, Watcher
from .web import make_server


def main() -> None:
    brick_observe.init("lidlesseye-watch")
    log = brick_observe.get_logger("lidless_watch")
    env = os.environ.get
    config = Config.load(Path(env("CONFIG", "/config/watch.yaml")))
    store = Store(Path(env("DATA", "/data")))
    settings = Settings(interval=float(env("INTERVAL", "60")), threshold=float(env("THRESHOLD", "0.05")),
                        noise=int(env("NOISE", "24")), keep_days=int(env("KEEP_DAYS", "30")))
    # PyTorch: seconds to import, so after the cheap parts.
    from .detect import Detector
    from .verify import Verifier

    detector = Detector.from_env()
    verifier = Verifier(config, env("CLIP_WEIGHTS", "/models/clip-vit-l-14-laion2b.bin"))
    log.info("models loaded", device=detector.device, tile=detector.tile, zones=[z.name for z in config.zones])
    candidates: queue.Queue = queue.Queue(maxsize=200)
    motion = partial(Motion, scale=float(env("MOTION_SCALE", "0.5")), var_threshold=float(env("MOTION_VAR", "25")),
                     dark_var_threshold=float(env("MOTION_DARK_VAR", "50")))
    spotter = Spotter(config, candidates, motion)
    # The night's snapshot: the stream's frames averaged while it's dark (stack.py).
    # A lambda: the stream it reads is made just below, and takes the stack's callbacks.
    stack = NightStack(lambda: stream.latest(), frames=int(env("NIGHT_STACK", "50")),
                       dark_below=float(env("NIGHT_BELOW", "40")), clahe=float(env("NIGHT_CLAHE", "2.0")))

    def on_frame(at: float, frame: np.ndarray) -> None:
        stack.add(at, frame)
        spotter(at, frame)

    def on_gone() -> None:
        stack.reset()
        spotter.gone()

    stream = Stream(env("STREAM", "rtsp://lidlesseye:8554/cam"), on_frame, on_gone)
    watcher = Watcher(stack.grab, detector, store, settings, config, verifier, candidates)
    stop = threading.Event()
    threading.Thread(target=stream.run, args=(stop,), name="stream", daemon=True).start()
    threading.Thread(target=watcher.run, args=(stop,), name="watch", daemon=True).start()
    server = make_server(store, "", int(env("PORT", "8080")), settings.interval)
    log.info("serving", port=server.server_address[1])
    try:
        server.serve_forever()
    finally:
        stop.set()


if __name__ == "__main__":
    main()
