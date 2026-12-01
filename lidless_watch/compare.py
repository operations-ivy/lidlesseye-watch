"""python -m lidless_watch.compare [DAY ...]: the whole frame against the
whole frame plus tiles, on frames already kept, to see what tiling adds.

Run it in the pod (it uses the same settings as the watcher, and the GPU):

    kubectl -n lidlesseye-watch exec deploy/lidlesseye-watch -- python -m lidless_watch.compare 2026-12-01

Without a day, every kept frame. Prints one line a frame, then the totals.
"""

from __future__ import annotations

import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

from .detect import Detector


def main(days: list[str]) -> None:
    env = os.environ.get
    images = Path(env("DATA", "/data")) / "frames"
    detector = Detector(env("WEIGHTS", "/models/yolov8x-oiv7.pt"), float(env("MIN_CONFIDENCE", "0.3")),
                        int(env("IMAGE_SIZE", "1280")), int(env("TILE", "640")) or 640,
                        int(env("TILE_OVERLAP", "160")), int(env("TILE_IMAGE_SIZE", "1280")))
    tile = detector.tile
    paths = sorted(p for day in (days or ["*"]) for p in images.glob(f"{day}/*.jpg") if ".boxes" not in p.name)
    totals = {"whole": Counter(), "tiled": Counter()}
    seconds = {"whole": 0.0, "tiled": 0.0}
    if paths and (first := cv2.imread(str(paths[0]))) is not None:
        detector(first)  # loads the model onto the GPU, so the first frame's time isn't the warm-up's
    for path in paths:
        if (frame := cv2.imread(str(path))) is None:
            continue
        counts = {}
        for mode, size in (("whole", 0), ("tiled", tile)):
            detector.tile = size
            started = time.perf_counter()
            counts[mode] = Counter(d.label for d in detector(frame))
            seconds[mode] += time.perf_counter() - started
            totals[mode] += counts[mode]
        gained = counts["tiled"] - counts["whole"]
        lost = counts["whole"] - counts["tiled"]
        print(f"{path.parent.name}/{path.name}: whole {counts['whole'].total()}, tiled {counts['tiled'].total()}"
              f"  +{dict(gained)} -{dict(lost)}")
    if not paths:
        print("no frames")
        return
    for mode in totals:
        print(f"{mode}: {totals[mode].total()} objects, {seconds[mode] / len(paths):.2f} s a frame,"
              f" {dict(totals[mode].most_common(15))}")


if __name__ == "__main__":
    main(sys.argv[1:])
