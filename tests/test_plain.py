import cv2
import numpy as np
import pytest

from streetchange import FeatureDetector, Params, Variant, analyze
from tests.synth import paste_square, textured_scene, warp


@pytest.mark.parametrize("detector", list(FeatureDetector))
def test_plain_localizes_a_square_after_registration(detector):
    before = textured_scene()
    true_homography = np.array([[1.0, 0, 38], [0, 1.0, -24], [0, 0, 1.0]])
    after = warp(paste_square(before, 230, 180, 60), true_homography)

    result = analyze(before, after, variant=Variant.PLAIN, detector=detector,
                     params=Params(working_long_side=640))

    assert result.detector == detector
    assert not result.low_confidence
    assert result.registration.inlier_count >= 15
    assert 0 < result.registration.inlier_ratio <= 1
    assert result.registration.overlap == pytest.approx(0.89, abs=0.02)
    corners = np.float64([[[0, 0], [639, 0], [639, 479], [0, 479]]])
    registered = cv2.perspectiveTransform(corners, result.registration.homography)
    np.testing.assert_allclose(registered, corners + [38, -24], atol=2)
    assert len(result.regions) == 1
    np.testing.assert_allclose(result.regions[0].bbox, (230, 180, 60, 60), atol=3)
