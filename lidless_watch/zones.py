"""python -m lidless_watch.zones OUT [IMAGE]: draw the config's zones on a
frame, to check them against the camera's view.

IMAGE defaults to the newest kept frame. In the pod:

    kubectl -n lidlesseye-watch exec deploy/lidlesseye-watch -- python -m lidless_watch.zones /tmp/zones.jpg
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2

from .config import Config
from .store import Store


def main(args: list[str]) -> None:
    if not 1 <= len(args) <= 2:
        sys.exit(__doc__)
    config = Config.load(Path(os.environ.get("CONFIG", "/config/watch.yaml")))
    source = Path(args[1]) if len(args) == 2 else Store(Path(os.environ.get("DATA", "/data"))).latest_image()
    if source is None or (frame := cv2.imread(str(source))) is None:
        sys.exit(f"no frame to draw on ({source})")
    height, width = frame.shape[:2]
    cv2.imwrite(args[0], config.map(width, height).draw(frame))
    print(f"{args[0]}: {[z.name for z in config.zones]} on {source}")


if __name__ == "__main__":
    main(sys.argv[1:])
