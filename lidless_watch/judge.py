"""What's kept: the detector's finds in the zones, and the moving things the
verifier can name.

A detection (the minute snapshots, detect.py) is kept when its label counts
as a target class, its box's center is in a zone that reports that class, it's
at least as confident as the zone asks, and the verifier, on its crop, agrees
with the class. It's then reported as the class (Sparrow becomes Bird).

A motion candidate (motion.py) gets its class from the verifier, choosing
between its zone's targets and what it might be instead (sky, branches, a
roof...): a sighting when the top choice is a target with at least the
config's verify_min. Rejected candidates are kept too (crop only), to tune by.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .config import Zone, ZoneMap
from .detect import Detection, brackets, label_tag
from .motion import Track
from .verify import crop

Verify = Callable[[Sequence[np.ndarray], Sequence[str]], list[dict[str, float]]]

PATH = (80, 200, 255)  # BGR: the track's path, the theme's amber


def admit(found: list[Detection], zones: ZoneMap, verify: Verify | None,
          frame: np.ndarray) -> tuple[list[Detection], Counter[str]]:
    """The detections worth keeping, as their classes, and how many were
    dropped for each reason (metrics.REASONS)."""
    config = zones.config
    dropped: Counter[str] = Counter()
    passed = []
    for d in found:
        x1, y1, x2, y2 = d.box
        zone = zones.zone_at((x1 + x2) / 2, (y1 + y2) / 2)
        name = config.class_of(d.label)
        if zone is None:
            dropped["outside"] += 1
        elif name is None:
            dropped["class"] += 1
        elif name not in zone.classes:
            dropped["zone"] += 1
        elif d.confidence < zone.min_confidence:
            dropped["confidence"] += 1
        else:
            passed.append((replace(d, label=name), zone))
    if verify is None:
        kept = [d for d, _ in passed]
    else:
        by_zone: dict[Zone, list[Detection]] = {}
        for d, zone in passed:
            by_zone.setdefault(zone, []).append(d)
        kept = []
        for zone, here in by_zone.items():
            verdicts = verify([crop(frame, d.box) for d in here], config.choices(zone))
            for d, scores in zip(here, verdicts, strict=True):
                if max(scores, key=scores.__getitem__) == d.label:
                    kept.append(d)
                else:
                    dropped["verifier"] += 1
    return sorted(kept, key=lambda d: d.confidence, reverse=True), dropped


@dataclass(frozen=True)
class Sighting:
    start: float
    end: float
    zone: str
    label: str  # the verifier's top choice
    probability: float
    accepted: bool  # a target, likely enough
    frames: int
    travel: float  # pixels, first to last
    speed: float  # pixels a second
    straightness: float  # 1: a straight line
    area: int  # pixels, at its biggest
    box: tuple[int, int, int, int]  # where it was biggest
    scores: dict[str, float]
    path: tuple[tuple[int, int], ...]  # its centers, in order
    contrast: float = 0.0  # grey levels it stood out by in the judged frame
    max_contrast: float = 0.0  # ... and where it was clearest


def judge(track: Track, zones: ZoneMap, verify: Verify) -> tuple[Sighting, np.ndarray]:
    """The verifier's verdict on a finished track, and its crop."""
    if track.best is None or track.frame is None:
        raise ValueError(f"track {track.id} has no frame to judge")
    config = zones.config
    zone = track.zone
    picture = crop(track.frame, track.best.box)
    [scores] = verify([picture], config.choices(zone))
    top = max(scores, key=scores.__getitem__)
    sighting = Sighting(
        start=track.start, end=track.end, zone=zone.name, label=top, probability=scores[top],
        accepted=top in zone.classes and scores[top] >= config.verify_min, frames=len(track.seen),
        travel=round(track.travel, 1), speed=round(track.speed, 1), straightness=round(track.straightness, 3),
        area=track.best.area, box=track.best.box, scores=scores,
        path=tuple((round(s.center[0]), round(s.center[1])) for s in track.seen),
        contrast=round(track.best.contrast, 1), max_contrast=round(track.contrast, 1))
    return sighting, picture


def draw(frame: np.ndarray, sighting: Sighting) -> np.ndarray:
    """The frame where the thing was biggest, with its path and a tag (KIND 87%)."""
    out = frame.copy()
    scale = max(out.shape[1] / 1920, 0.5)
    points = np.array(sighting.path, np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [points], False, PATH, max(round(2 * scale), 1), cv2.LINE_AA)
    x1, y1, x2, y2 = sighting.box
    grow = max(12 - (x2 - x1), 12 - (y2 - y1), 0) // 2 + 4  # a speck's reticle a little bigger than it
    box = (x1 - grow, y1 - grow, x2 + grow, y2 + grow)
    thick = max(round(2 * scale), 1)
    brackets(out, box, thick)
    label_tag(out, box, f"{sighting.label.upper()} {sighting.probability:.0%}", scale, thick)
    return out
