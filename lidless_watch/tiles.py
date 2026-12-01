"""Tiled detection: small, far-off things get more of the model's pixels.

The whole frame at 1280 pixels shrinks a bird across the street to a few
pixels. So the frame is also cut into overlapping square tiles, each given
to the model at full size, and what the tiles find is added to what the
whole frame found (the idea of SAHI, slicing aided hyper inference).

Two kinds of duplicate are then removed:

- A box that touches a tile's inner edge (one that isn't also the frame's
  edge) is cut off by the tile, so it's dropped: an object smaller than the
  overlap is whole in a neighbouring tile, and a bigger one is found by the
  whole-frame pass.
- Of two boxes with the same label, the less confident goes when they mostly
  overlap (intersection over union) or when it lies mostly inside the other
  (the trees a tile finds inside the tree the whole frame found).

Nothing here needs the model: `detect` takes the function that runs it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # detect.py imports this module
    from .detect import Detection

Box = tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels

EDGE = 2  # pixels: a box this close to a tile's inner edge is cut off by it


def starts(length: int, size: int, overlap: int) -> list[int]:
    """Where tiles of size start along length: overlap apart at least, the
    last one flush with the end."""
    if length <= size:
        return [0]
    return [*range(0, length - size, size - overlap), length - size]


def tiles(width: int, height: int, size: int, overlap: int) -> list[Box]:
    """The tiles covering a width x height frame, row by row."""
    return [(x, y, min(x + size, width), min(y + size, height))
            for y in starts(height, size, overlap) for x in starts(width, size, overlap)]


def cut_off(box: Box, tile: Box, width: int, height: int) -> bool:
    """Whether box (in frame pixels) touches an edge of tile that is inside the frame."""
    x1, y1, x2, y2 = box
    tx1, ty1, tx2, ty2 = tile
    return ((tx1 > 0 and x1 <= tx1 + EDGE) or (ty1 > 0 and y1 <= ty1 + EDGE)
            or (tx2 < width and x2 >= tx2 - EDGE) or (ty2 < height and y2 >= ty2 - EDGE))


def detect(predict: Callable[[np.ndarray], list[Detection]], frame: np.ndarray, size: int,
           overlap: int) -> list[Detection]:
    """What predict finds in each tile of frame, in frame pixels, without the
    boxes a tile cut off."""
    height, width = frame.shape[:2]
    found: list[Detection] = []
    for tile in tiles(width, height, size, overlap):
        x1, y1, x2, y2 = tile
        for d in predict(frame[y1:y2, x1:x2]):
            bx1, by1, bx2, by2 = d.box
            box = (bx1 + x1, by1 + y1, bx2 + x1, by2 + y1)
            if not cut_off(box, tile, width, height):
                found.append(replace(d, box=box))
    return found


def area(box: Box) -> int:
    x1, y1, x2, y2 = box
    return max(x2 - x1, 0) * max(y2 - y1, 0)


def intersection(a: Box, b: Box) -> int:
    """The area two boxes share (0 if they don't meet)."""
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def merge(found: list[Detection], iou: float = 0.5, inside: float = 0.8) -> list[Detection]:
    """found without duplicates, most confident first: a box goes if a more
    confident one with the same label overlaps it by more than iou
    (intersection over union) or holds more than inside of its area."""
    kept: list[Detection] = []
    for d in sorted(found, key=lambda d: d.confidence, reverse=True):
        own = area(d.box)
        for k in kept:
            if k.label != d.label:
                continue
            common = intersection(d.box, k.box)
            if common > iou * (own + area(k.box) - common) or common > inside * own:
                break
        else:
            kept.append(d)
    return kept
