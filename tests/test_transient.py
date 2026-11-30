from streetchange import Params, TransientBox, TransientKind, analyze
from tests.synth import textured_scene, paste_square


def test_transient_object_suppresses_a_change_region():
    class Detector:
        def detect(self, image):
            return [TransientBox((200, 150, 120, 120), TransientKind.PERSON)]

    before = textured_scene()
    after = paste_square(before, 230, 180, 60, (230, 230, 230))
    result = analyze(before, after, params=Params(working_long_side=640), transient_detector=Detector())
    assert not result.regions
    assert len(result.suppressed) == 1
    assert result.suppressed[0].reason == TransientKind.PERSON
    assert not result.mask.any()


def test_suppression_uses_each_image_and_the_largest_overlap():
    before = textured_scene()
    after = paste_square(before, 230, 180, 60, (230, 230, 230))
    class Detector:
        def __init__(self, boxes):
            self.boxes = iter(boxes)
        def detect(self, image):
            return next(self.boxes)
    person = TransientBox((200, 150, 120, 120), TransientKind.PERSON)
    vehicle = TransientBox((230, 180, 35, 60), TransientKind.VEHICLE)
    for boxes in [([person], []), ([], [person]), ([vehicle], [person])]:
        result = analyze(before, after, params=Params(working_long_side=640), transient_detector=Detector(boxes))
        assert len(result.suppressed) == 1
        assert result.suppressed[0].reason == TransientKind.PERSON


def test_small_overlap_keeps_the_change_and_other_variants_ignore_detector():
    from streetchange import Variant
    before = textured_scene()
    after = paste_square(before, 230, 180, 60, (230, 230, 230))
    class Detector:
        def detect(self, image):
            return [TransientBox((230, 180, 10, 60), TransientKind.PERSON)]
    result = analyze(before, after, params=Params(working_long_side=640), transient_detector=Detector())
    assert result.regions and not result.suppressed
    class Forbidden:
        def detect(self, image):
            raise AssertionError("Detector must be ignored")
    for variant in (Variant.BASELINE, Variant.PLAIN):
        result = analyze(before, after, variant=variant, params=Params(working_long_side=640), transient_detector=Forbidden())
        assert result.regions and not result.suppressed
