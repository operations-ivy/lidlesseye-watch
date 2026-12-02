"""python -m lidless_watch.zones OUT [IMAGE]: draw the config's zones on a
frame, to check them against the camera's view.

IMAGE defaults to the newest kept frame. In the pod:

    kubectl -n lidlesseye-watch exec deploy/lidlesseye-watch -- python -m lidless_watch.zones /tmp/zones.jpg
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2

from .config import Config
from .store import Store


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m lidless_watch.zones", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="where to write the drawing (.jpg or .png)")
    parser.add_argument("image", type=Path, nargs="?", help="the frame to draw on")
    args = parser.parse_args(argv)
    config = Config.load(Path(os.environ.get("CONFIG", "/config/watch.yaml")))
    source = args.image or Store(Path(os.environ.get("DATA", "/data"))).latest_image()
    if source is None:
        sys.exit("no kept frame to draw on: give an IMAGE")
    frame = cv2.imread(str(source))
    if frame is None:
        sys.exit(f"can't read {source}")
    height, width = frame.shape[:2]
    if not cv2.imwrite(str(args.out), config.map(width, height).draw(frame)):
        sys.exit(f"can't write {args.out}")
    print(f"{args.out}: {[z.name for z in config.zones]} on {source}")


if __name__ == "__main__":
    main()
