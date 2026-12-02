import numpy as np

from lidless_watch.detect import Detection
from lidless_watch.judge import admit, draw, judge
from lidless_watch.verify import crop
from tests.helpers import FakeVerifier, config, scene, track


def zones():
    return config().map(1920, 1080)


def test_admit_keeps_what_the_zones_allow_as_its_class():
    found = [
        Detection("Sparrow", 0.5, (100, 100, 120, 115)),  # sky, a Bird: kept as Bird
        Detection("Tree", 0.9, (0, 0, 400, 500)),  # not a class
        Detection("Airplane", 0.6, (1300, 850, 1400, 900)),  # the near roof: no zone
        Detection("Airplane", 0.6, (100, 600, 200, 650)),  # the ridge doesn't report planes
        Detection("Squirrel", 0.3, (100, 600, 140, 630)),  # the ridge wants 0.4
    ]
    verify = FakeVerifier({"Bird": 0.9})
    kept, dropped = admit(found, zones(), verify, scene())
    assert kept == [Detection("Bird", 0.5, (100, 100, 120, 115))]
    assert dropped == {"class": 1, "outside": 1, "zone": 1, "confidence": 1}
    assert verify.seen == [(1, ("Airplane", "Bird", "Sky", "Branches"))]


def test_admit_drops_what_the_verifier_disagrees_with():
    found = [Detection("Bird", 0.7, (100, 100, 120, 115))]
    kept, dropped = admit(found, zones(), FakeVerifier({"Bird": 0.2, "Sky": 0.7}), scene())
    assert kept == []
    assert dropped == {"verifier": 1}


def test_admit_without_a_verifier_only_filters():
    kept, _ = admit([Detection("Bird", 0.7, (100, 100, 120, 115))], zones(), None, scene())
    assert [d.label for d in kept] == ["Bird"]


def test_judge_names_a_track_and_accepts_a_sure_target():
    sighting, picture = judge(track(), zones(), FakeVerifier({"Airplane": 0.7, "Bird": 0.2, "Sky": 0.1}))
    assert sighting.label == "Airplane" and sighting.accepted
    assert sighting.zone == "sky" and sighting.frames == 6
    assert sighting.travel == 100.0 and sighting.straightness == 1.0
    assert sighting.path[0] == (306, 202)
    assert picture.shape[0] == picture.shape[1] >= 32
    assert draw(scene(), sighting).shape == (1080, 1920, 3)


def test_judge_rejects_what_isnt_a_target_or_isnt_sure():
    sighting, _ = judge(track(), zones(), FakeVerifier({"Sky": 0.8, "Bird": 0.2}))
    assert sighting.label == "Sky" and not sighting.accepted
    unsure, _ = judge(track(), zones(), FakeVerifier({"Bird": 0.35, "Sky": 0.33, "Branches": 0.32}))
    assert unsure.label == "Bird" and not unsure.accepted


def test_a_crop_is_square_padded_and_inside_the_frame():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    assert crop(frame, (100, 100, 110, 104)).shape == (32, 32, 3)  # small: the smallest crop
    assert crop(frame, (100, 100, 200, 150)).shape == (200, 200, 3)  # twice its longer side
    assert crop(frame, (0, 0, 20, 20)).shape == (40, 40, 3)  # at the corner, moved in
    assert crop(frame, (0, 0, 1900, 1000)).shape == (1080, 1080, 3)  # never more than the frame


def test_a_sighting_carries_its_contrast_where_judged_and_at_its_clearest():
    t = track()
    t.seen[2].contrast = 40.0  # its clearest, but not its biggest (all are 48 px): best stays the first
    sighting, _ = judge(t, zones(), FakeVerifier({"Airplane": 0.9}))
    assert (sighting.contrast, sighting.max_contrast) == (0.0, 40.0)
