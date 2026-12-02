"""What the watcher looks for, and where: the YAML config (k8s_config/watch.yaml).

- **Classes** are the few kinds of thing reported (Airplane, Bird, Squirrel,
  ...). Each names the model's labels that count as it (Eagle, Owl and Raven
  are all Bird) and the text prompts the verifier (verify.py) compares a crop
  with. A class that isn't a `target` is something a crop may turn out to be
  instead (empty sky, branches, a roof): it's never reported.
- **Zones** are polygons in the frame's pixels (the config's `frame` size;
  another size is scaled). Each lists the target classes it may report and
  how confident the model must be, and whether moving things are tracked in
  it (motion.py). Anything outside every zone is ignored: the near roof.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

Point = tuple[int, int]


@dataclass(frozen=True)
class Class:
    name: str
    prompts: tuple[str, ...]
    target: bool = False
    labels: tuple[str, ...] = ()  # the detector's labels that are this class

    @classmethod
    def from_dict(cls, name: str, doc: dict[str, Any]) -> Class:
        return cls(name, tuple(doc["prompts"]), bool(doc.get("target", False)), tuple(doc.get("labels", ())))


@dataclass(frozen=True)
class Zone:
    name: str
    polygon: tuple[Point, ...]  # in the config's frame pixels
    classes: tuple[str, ...]  # the target classes it may report
    min_confidence: float = 0.3  # the detector's, for a detection in it
    motion: bool = False  # track moving things in it
    min_area: int = 4  # pixels: a moving blob smaller than this is noise
    max_area: int = 40_000  # pixels: bigger is the light or a cloud, not a thing
    min_travel: float = 20  # pixels a track must cover, first to last, to be a candidate

    @classmethod
    def from_dict(cls, name: str, doc: dict[str, Any]) -> Zone:
        """A zone from its YAML; a setting left out keeps its default."""
        settings = {k: doc[k] for k in ZONE_SETTINGS if k in doc}
        return cls(name, tuple((int(x), int(y)) for x, y in doc["polygon"]), tuple(doc.get("classes", ())),
                   **settings)


ZONE_SETTINGS = ("min_confidence", "motion", "min_area", "max_area", "min_travel")


@dataclass(frozen=True)
class Config:
    frame: tuple[int, int]  # width, height the polygons are drawn for
    classes: dict[str, Class]
    zones: tuple[Zone, ...]
    verify_min: float = 0.4  # the verifier's probability a motion candidate's class needs

    @classmethod
    def load(cls, path: Path) -> Config:
        return cls.parse(yaml.safe_load(path.read_text(encoding="utf-8")))

    @classmethod
    def parse(cls, doc: dict[str, Any]) -> Config:
        classes = {name: Class.from_dict(name, c) for name, c in doc["classes"].items()}
        zones = tuple(Zone.from_dict(name, z) for name, z in doc["zones"].items())
        for zone in zones:
            if unknown := [c for c in zone.classes if c not in classes or not classes[c].target]:
                raise ValueError(f"zone {zone.name}: {unknown} aren't target classes")
            if len(zone.polygon) < 3:
                raise ValueError(f"zone {zone.name}: a polygon needs three points at least")
        width, height = doc["frame"]
        extra = {"verify_min": float(doc["verify_min"])} if "verify_min" in doc else {}
        return cls((int(width), int(height)), classes, zones, **extra)

    def class_of(self, label: str) -> str | None:
        """The target class a detector label counts as, if any."""
        for c in self.classes.values():
            if c.target and label in c.labels:
                return c.name
        return None

    def others(self) -> tuple[str, ...]:
        """The classes that aren't targets: what a crop may be instead."""
        return tuple(c.name for c in self.classes.values() if not c.target)

    def choices(self, zone: Zone) -> tuple[str, ...]:
        """What the verifier chooses between for something in zone."""
        return zone.classes + self.others()

    def map(self, width: int, height: int) -> ZoneMap:
        return ZoneMap(self, width, height)


class ZoneMap:
    """The zones drawn on a frame of one size: which zone a point is in, and
    the motion zones as a mask."""

    def __init__(self, config: Config, width: int, height: int):
        self.config, self.width, self.height = config, width, height
        sx, sy = width / config.frame[0], height / config.frame[1]
        self.labels = np.zeros((height, width), np.uint8)  # 0: no zone; i + 1: zones[i]
        for i, zone in enumerate(config.zones):  # a later zone wins where they overlap
            points = np.array([(round(x * sx), round(y * sy)) for x, y in zone.polygon], np.int32)
            cv2.fillPoly(self.labels, [points], i + 1)

    def zone_at(self, x: float, y: float) -> Zone | None:
        col = min(max(int(x), 0), self.width - 1)
        row = min(max(int(y), 0), self.height - 1)
        i = int(self.labels[row, col])
        return self.config.zones[i - 1] if i else None

    def mask(self, zones: Iterable[Zone]) -> np.ndarray:
        """255 inside any of zones, 0 elsewhere."""
        ids = [self.config.zones.index(z) + 1 for z in zones]
        return np.where(np.isin(self.labels, ids), 255, 0).astype(np.uint8)

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """A copy of frame with each zone tinted and named, to check them against the view."""
        colors = [(62, 159, 225), (80, 200, 120), (60, 120, 240), (200, 120, 220), (220, 200, 60)]
        out = frame.copy()
        tint = frame.copy()
        for i in range(len(self.config.zones)):
            tint[self.labels == i + 1] = colors[i % len(colors)]
        cv2.addWeighted(tint, 0.35, out, 0.65, 0, dst=out)
        for i, zone in enumerate(self.config.zones):
            ys, xs = np.nonzero(self.labels == i + 1)
            if len(xs):
                cv2.putText(out, zone.name.upper(), (int(xs.mean()) - 40, int(ys.mean())), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (255, 255, 255), 3, cv2.LINE_AA)
        return out
