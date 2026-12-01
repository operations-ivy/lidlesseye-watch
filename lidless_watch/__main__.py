"""python -m lidless_watch: the watch loop in a thread and the page in front.

Settings from the environment (k8s_config/watch-deployment.yaml):

    STREAM      the camera's RTSP stream (rtsp://lidlesseye:8554/cam)
    DATA        where frames and watch.db are kept (/data)
    WEIGHTS     the model (/models/yolov8x-oiv7.pt, in the image)
    INTERVAL    seconds between frames (60)
    THRESHOLD   share of the view that must change to process a frame (0.05)
    NOISE       grey levels a cell must move to count as changed (24)
    MIN_CONFIDENCE  detections below this are dropped (0.3)
    IMAGE_SIZE  the long side the model sees (1280)
    TILE        also look at tiles this many pixels square (640; 0: off)
    TILE_OVERLAP    pixels neighbouring tiles share at least (160)
    TILE_IMAGE_SIZE the side the model sees a tile at (1280)
    KEEP_DAYS   days of processed frames kept (30)
    PORT        the page's port (8080)
"""

from __future__ import annotations

import os
import threading
from functools import partial
from pathlib import Path

import brick_observe

from .grab import grab
from .store import Store
from .watch import Settings, Watcher
from .web import make_server


def main() -> None:
    brick_observe.init("lidlesseye-watch")
    log = brick_observe.get_logger("lidless_watch")
    env = os.environ.get
    store = Store(Path(env("DATA", "/data")))
    settings = Settings(interval=float(env("INTERVAL", "60")), threshold=float(env("THRESHOLD", "0.05")),
                        noise=int(env("NOISE", "24")), keep_days=int(env("KEEP_DAYS", "30")))
    from .detect import Detector  # PyTorch: seconds to import, so after the cheap parts

    detector = Detector(env("WEIGHTS", "/models/yolov8x-oiv7.pt"), float(env("MIN_CONFIDENCE", "0.3")),
                        int(env("IMAGE_SIZE", "1280")), int(env("TILE", "640")), int(env("TILE_OVERLAP", "160")),
                        int(env("TILE_IMAGE_SIZE", "1280")))
    log.info("model loaded", device=detector.device, tile=detector.tile)
    watcher = Watcher(partial(grab, env("STREAM", "rtsp://lidlesseye:8554/cam")), detector, store, settings)
    stop = threading.Event()
    threading.Thread(target=watcher.run, args=(stop,), name="watch", daemon=True).start()
    server = make_server(store, "", int(env("PORT", "8080")))
    log.info("serving", port=server.server_address[1])
    try:
        server.serve_forever()
    finally:
        stop.set()


if __name__ == "__main__":
    main()
