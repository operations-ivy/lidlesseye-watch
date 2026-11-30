from lidless_watch import change
from tests.helpers import scene

NOISE = 24


def moved(a, b) -> float:
    return change.changed(change.signature(a), change.signature(b), NOISE)


def test_the_same_view_with_sensor_noise_has_not_changed():
    assert moved(scene(seed=1), scene(seed=2)) < 0.01


def test_the_whole_view_getting_brighter_has_not_changed():
    # A cloud passing, or the camera's exposure: everything shifts together.
    assert moved(scene(), scene(brightness=35)) < 0.01


def test_something_new_in_view_has_changed():
    # A 300x500 shape in a 1920x1080 frame: about 7% of the view.
    assert moved(scene(), scene(box=(800, 300, 1100, 800))) > 0.05


def test_a_tiny_flicker_is_below_the_threshold():
    assert moved(scene(), scene(box=(10, 10, 40, 40))) < 0.01
