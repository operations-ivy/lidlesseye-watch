"""Name the objects in a frame, and draw them.

The model is YOLOv8x trained on Open Images V7: 600 kinds of object (person,
bird, squirrel, tree, roof, car, cat, ...), the broadest list a dependable
detector has. It runs on bricktop's RTX 2060 (CUDA), or on the CPU anywhere
else, slowly. Besides the whole frame, it can look at overlapping tiles of
it, so small, far-off things get more pixels (tiles.py). Ultralytics and
PyTorch are imported only when a Detector is made: the tests use a stand-in.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np

from . import tiles

# The theme's accent blue and background (homelab-context docs/theme.md), as BGR.
BOX = (225, 159, 62)
INK = (24, 19, 17)


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels


class Detector:
    def __init__(self, weights: str, min_confidence: float = 0.25, size: int = 1280, tile: int = 0,
                 tile_overlap: int = 160, tile_size: int = 1280, device: str | None = None):
        # Ultralytics writes its settings under its config dir: somewhere
        # writable on a read-only root filesystem.
        os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
        os.environ.setdefault("YOLO_OFFLINE", "1")
        import torch
        from ultralytics import YOLO

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(weights)
        self.min_confidence = min_confidence
        self.size = size  # the long side the model sees: 1280 keeps small, far things
        self.tile = tile  # the tiles' side in frame pixels; 0: the whole frame only
        self.tile_overlap = tile_overlap  # at least this many pixels shared by neighbouring tiles
        self.tile_size = tile_size  # the side the model sees a tile at: 640 at 1280 is twice the detail

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ, tile: int | None = None) -> Detector:
        """A Detector set up from the environment (__main__.py lists the
        settings); tile, if given, in place of TILE."""
        return cls(env.get("WEIGHTS", "/models/yolov8x-oiv7.pt"),
                   min_confidence=float(env.get("MIN_CONFIDENCE", "0.25")),
                   size=int(env.get("IMAGE_SIZE", "1280")),
                   tile=int(env.get("TILE", "640")) if tile is None else tile,
                   tile_overlap=int(env.get("TILE_OVERLAP", "160")),
                   tile_size=int(env.get("TILE_IMAGE_SIZE", "1280")))

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        found = self.predict(frame, self.size)
        if not self.tile:
            return found
        in_tiles = tiles.detect(lambda part: self.predict(part, self.tile_size), frame, self.tile,
                                self.tile_overlap)
        return tiles.merge(found + in_tiles)

    def predict(self, image: np.ndarray, size: int) -> list[Detection]:
        """What the model finds in image, seen with size pixels on its long side."""
        [result] = self.model.predict(image, conf=self.min_confidence, imgsz=size,
                                      device=self.device, verbose=False)
        boxes = result.boxes
        found = []
        for (x1, y1, x2, y2), conf, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(),
                                               strict=True):
            box = (round(x1), round(y1), round(x2), round(y2))
            found.append(Detection(result.names[int(cls)], round(float(conf), 3), box))
        return found


def brackets(out: np.ndarray, box: tuple[int, int, int, int], thick: int) -> None:
    """A targeting reticle: the box's four corners, with a faint full outline."""
    x1, y1, x2, y2 = box
    arm = max(min(x2 - x1, y2 - y1) // 4, 6)
    faint = out.copy()
    cv2.rectangle(faint, (x1, y1), (x2, y2), BOX, 1)
    cv2.addWeighted(faint, 0.35, out, 0.65, 0, dst=out)
    for (x, y), (dx, dy) in (((x1, y1), (1, 1)), ((x2, y1), (-1, 1)), ((x1, y2), (1, -1)), ((x2, y2), (-1, -1))):
        cv2.line(out, (x, y), (x + dx * arm, y), BOX, thick + 1, cv2.LINE_AA)
        cv2.line(out, (x, y), (x, y + dy * arm), BOX, thick + 1, cv2.LINE_AA)


def annotate(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """A copy of frame with a reticle and a tag (KIND 87%) on each detection."""
    out = frame.copy()
    scale = max(out.shape[1] / 1920, 0.5)
    thick = max(round(2 * scale), 1)
    for d in detections:
        brackets(out, d.box, thick)
        label_tag(out, d.box, f"{d.label.upper()} {d.confidence:.0%}", scale, thick)
    return out


def label_tag(out: np.ndarray, box: tuple[int, int, int, int], text: str, scale: float, thick: int) -> None:
    """text on a filled tag above box's top left corner."""
    x1, y1, *_ = box
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, thick)
    x1 = min(max(x1, 0), out.shape[1] - w - 6)
    top = max(y1 - h - base - 4, 0)
    cv2.rectangle(out, (x1, top), (x1 + w + 6, top + h + base + 4), BOX, -1)
    cv2.putText(out, text, (x1 + 3, top + h + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, INK, thick, cv2.LINE_AA)
