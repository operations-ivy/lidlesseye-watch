from pathlib import Path

import pytest

from lidless_watch.config import Config
from tests.helpers import CONFIG, config


def test_classes_and_what_the_detector_calls_them():
    c = config()
    assert c.class_of("Sparrow") == "Bird"
    assert c.class_of("Aircraft") == "Airplane"
    assert c.class_of("Tree") is None
    assert c.class_of("Dairy Product") is None
    assert c.others() == ("Sky", "Branches")
    sky = c.zones[0]
    assert c.choices(sky) == ("Airplane", "Bird", "Sky", "Branches")


def test_which_zone_a_point_is_in():
    zones = config().map(1920, 1080)
    assert zones.zone_at(100, 100).name == "sky"
    assert zones.zone_at(100, 700).name == "ridge"
    assert zones.zone_at(1500, 900) is None  # the near roof
    assert zones.zone_at(-5, 5000) is None  # clamped to the frame: the bottom left corner is in no zone


def test_another_frame_size_is_scaled():
    zones = config().map(960, 540)
    assert zones.zone_at(50, 50).name == "sky"
    assert zones.zone_at(50, 350).name == "ridge"
    assert zones.mask(z for z in zones.config.zones if z.name == "sky")[:270].all()


@pytest.mark.parametrize("change, message", [
    ({"classes": ["Sky"]}, "target"),
    ({"classes": ["Dragon"]}, "target"),
    ({"polygon": [[0, 0], [5, 5]]}, "three points"),
])
def test_a_bad_zone_is_refused(change, message):
    doc = {**CONFIG, "zones": {**CONFIG["zones"], "sky": {**CONFIG["zones"]["sky"], **change}}}
    with pytest.raises(ValueError, match=message):
        Config.parse(doc)


def test_the_shipped_config_loads():

    shipped = Config.load(Path(__file__).parent.parent / "k8s_config" / "watch.yaml")
    assert {z.name for z in shipped.zones} == {"trees", "sky", "ridge"}
    assert shipped.class_of("Eagle") == "Bird"
    zones = shipped.map(1920, 1080)
    assert zones.zone_at(1200, 100).name == "sky"
    # The first day's three finds besides trees, all wrong, all on the near roof (2026-12-01).
    for x1, y1, x2, y2 in [(192, 842, 604, 973), (300, 840, 388, 919), (1573, 786, 1920, 1080)]:
        assert zones.zone_at((x1 + x2) / 2, (y1 + y2) / 2) is None
