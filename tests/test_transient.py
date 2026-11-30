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
