import cv2
import numpy as np
import pytest

from streetchange import (
    ChangeRegion, Params, SuppressedRegion, TransientBox, TransientKind,
    Variant, analyze, default_transient_detector,
)
from tests.synth import paste_square, textured_scene, warp


@pytest.mark.parametrize("reason,label", [
    (TransientKind.VEHICLE, "suppressed: vehicle"),
    (TransientKind.PERSON, "suppressed: person"),
])
def test_suppressed_region_label(reason, label):
    region = ChangeRegion((0, 0, 1, 1), 1, 1.0, np.ones((1, 1), dtype=bool))
    assert SuppressedRegion(region, reason).label == label


@pytest.mark.parametrize("before_kinds,after_kinds", [
    (["person"], []),
    ([], ["person"]),
    ([], ["person", "vehicle"]),
    ([], ["vehicle", "person"]),
])
def test_suppression_uses_before_and_warped_after(before_kinds, after_kinds):
    before = textured_scene()
    changed = paste_square(before, 230, 180, 60, (230, 230, 230))
    after = warp(changed, np.array([[1., 0, 85], [0, 1., -24], [0, 0, 1.]]))
    boxes = {
        "person": TransientBox((200, 150, 120, 120), TransientKind.PERSON),
        "vehicle": TransientBox((230, 180, 35, 60), TransientKind.VEHICLE),
    }

    class Detector:
        def detect(self, image):
            if np.array_equal(image, before):
                return [boxes[kind] for kind in before_kinds]
            # The bright square covers this patch only in the warped After.
            if image[200:220, 245:265].min() >= 225:
                return [boxes[kind] for kind in after_kinds]
            return []

    result = analyze(before, after, params=Params(working_long_side=640), transient_detector=Detector())

    assert not result.regions
    assert len(result.suppressed) == 1
    assert result.suppressed[0].reason == TransientKind.PERSON
    assert not result.mask.any()


def test_small_overlaps_are_not_combined():
    before = textured_scene()
    after = paste_square(before, 230, 180, 60, (230, 230, 230))

    class Detector:
        def detect(self, image):
            return [
                TransientBox((230, 180, 19, 60), TransientKind.PERSON),
                TransientBox((270, 180, 19, 60), TransientKind.PERSON),
            ]

    result = analyze(before, after, params=Params(working_long_side=640), transient_detector=Detector())
    assert len(result.regions) == 1
    assert not result.suppressed


@pytest.mark.parametrize("variant", [Variant.BASELINE, Variant.PLAIN])
def test_other_variants_ignore_detector(variant):
    before = textured_scene()
    after = paste_square(before, 230, 180, 60, (230, 230, 230))

    class Detector:
        def detect(self, image):
            raise AssertionError("Detector must be ignored")

    result = analyze(
        before, after, variant=variant, params=Params(working_long_side=640), transient_detector=Detector()
    )
    assert result.regions
    assert not result.suppressed


def test_default_detector_clips_boxes_and_suppresses_overlapping_detections(monkeypatch, tmp_path):
    class HOG:
        def setSVMDetector(self, detector):
            pass

        def detectMultiScale(self, image, **kwargs):
            return [(-4, 10, 64, 128), (0, 12, 60, 128), (90, 10, 40, 128)], [0.8, 0.5, 0.0]

    monkeypatch.setattr(cv2, "HOGDescriptor", HOG)
    monkeypatch.setenv("STREETCHANGE_MODELS", str(tmp_path))
    boxes = default_transient_detector().detect(np.zeros((160, 120, 3), dtype=np.uint8))

    assert boxes == [
        TransientBox((0, 10, 60, 128), TransientKind.PERSON, 0.8),
        TransientBox((90, 10, 30, 128), TransientKind.PERSON, 0.0),
    ]


def test_exactly_half_of_region_pixels_is_enough():
    before = textured_scene()
    after = paste_square(before, 230, 180, 60, (230, 230, 230))
    params = Params(working_long_side=640)
    region = analyze(before, after, params=params).regions[0]
    # This box covers half the connected pixels and less than half its bounding box.
    assert region.bbox == (230, 181, 59, 58)
    assert region.mask[28:, :55].sum() * 2 == region.area

    class Detector:
        def detect(self, image):
            return [TransientBox((230, 209, 55, 30), TransientKind.PERSON)]

    result = analyze(before, after, params=params, transient_detector=Detector())

    assert not result.regions
    assert len(result.suppressed) == 1
    assert result.suppressed[0].reason == TransientKind.PERSON
