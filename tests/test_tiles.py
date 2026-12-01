import numpy as np
import pytest

from lidless_watch import tiles
from lidless_watch.detect import Detection


def test_a_1080p_frame_is_eight_overlapping_tiles():
    got = tiles.tiles(1920, 1080, 640, 160)
    assert got == [(0, 0, 640, 640), (480, 0, 1120, 640), (960, 0, 1600, 640), (1280, 0, 1920, 640),
                   (0, 440, 640, 1080), (480, 440, 1120, 1080), (960, 440, 1600, 1080), (1280, 440, 1920, 1080)]


def test_a_frame_smaller_than_a_tile_is_one_tile():
    assert tiles.tiles(500, 300, 640, 160) == [(0, 0, 500, 300)]


@pytest.mark.parametrize(("box", "cut"), [
    ((1000, 100, 1120, 200), True),  # the tile's right edge, inside the frame
    ((600, 500, 700, 640), True),  # its bottom edge
    ((600, 0, 700, 100), False),  # its top edge is the frame's
    ((600, 100, 700, 200), False),  # clear of every edge
])
def test_a_box_on_an_inner_tile_edge_is_cut_off_but_not_on_the_frame_edge(box, cut):
    assert tiles.cut_off(box, (480, 0, 1120, 640), 1920, 1080) is cut


class TilePredictor:
    """Finds a bird at the same spot in each tile it sees, in tile pixels,
    and one on each tile's right edge."""

    def __init__(self):
        self.shapes = []

    def __call__(self, part: np.ndarray) -> list[Detection]:
        self.shapes.append(part.shape[:2])
        width = part.shape[1]
        return [Detection("Bird", 0.5, (10, 20, 30, 40)), Detection("Bird", 0.5, (width - 20, 20, width, 40))]


def test_tile_detections_are_in_frame_pixels_and_cut_offs_are_dropped():
    predict = TilePredictor()
    found = tiles.detect(predict, np.zeros((1080, 1920, 3), np.uint8), 640, 160)
    assert predict.shapes == [(640, 640)] * 8
    boxes = [d.box for d in found]
    assert (10, 20, 30, 40) in boxes and (1290, 460, 1310, 480) in boxes
    # The right-edge birds are cut off in every tile but the last of each row.
    assert (1900, 20, 1920, 40) in boxes and (1100, 20, 1120, 40) not in boxes
    assert len(found) == 8 + 2


def test_the_less_confident_of_two_matching_boxes_goes():
    found = [Detection("Bird", 0.4, (102, 100, 202, 200)), Detection("Bird", 0.9, (100, 100, 200, 200))]
    assert tiles.merge(found) == [found[1]]


def test_a_box_inside_a_more_confident_one_with_its_label_goes():
    tree = Detection("Tree", 0.8, (0, 0, 1000, 800))
    assert tiles.merge([Detection("Tree", 0.5, (100, 100, 300, 300)), tree]) == [tree]


def test_different_labels_and_separate_boxes_stay():
    found = [Detection("Tree", 0.8, (0, 0, 1000, 800)), Detection("Bird", 0.5, (100, 100, 130, 130)),
             Detection("Tree", 0.6, (1200, 0, 1400, 400))]
    assert tiles.merge(found) == [found[0], found[2], found[1]]  # most confident first
