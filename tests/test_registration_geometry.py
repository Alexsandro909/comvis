import cv2
import numpy as np
import pytest

from streetchange import FeatureDetector, Params, Variant, analyze
from tests.synth import textured_scene


@pytest.mark.parametrize("homography,accepted", [
    (np.eye(3), True),
    (np.array([[1.02, -0.03, 4], [0.03, 1.02, -3], [0, 0, 1]]), True),
    (np.diag([0.01, 0.01, 1]), False),
    (np.diag([3., 3., 1]), False),
    (np.array([[1., 0, 0], [0, 1, 0], [0.01, 0, 1]]), False),
    (np.array([[1., 0, 0], [0, 1, 0], [0, 0, 0]]), False),
    # A projective horizon through the image gives a non-convex quadrilateral.
    (np.array([[1., 0, 0], [0, 1, 0], [-0.01, 0, 1]]), False),
])
def test_estimated_registration_geometry(monkeypatch, homography, accepted):
    before = textured_scene(320, 240)

    def estimate(source, target, method, threshold, **kwargs):
        assert method == cv2.USAC_MAGSAC
        assert kwargs == {"maxIters": 10000, "confidence": 0.999}
        return homography * 2, np.ones((len(source), 1), np.uint8)

    monkeypatch.setattr(cv2, "findHomography", estimate)
    result = analyze(before, before, variant=Variant.PLAIN,
                     params=Params(working_long_side=320, max_warp_perspective=10
                                   if homography[2, 0] < 0 else 0.3))
    if accepted:
        np.testing.assert_allclose(result.registration.homography, homography)
        assert result.registration.inlier_count > 0
        assert not result.low_confidence
    else:
        np.testing.assert_array_equal(result.registration.homography, np.eye(3))
        assert result.registration.inlier_count == 0
        assert result.registration.inlier_ratio == 0
        assert result.low_confidence


@pytest.mark.parametrize("detector", list(FeatureDetector))
def test_no_estimate_uses_identity(detector):
    before = np.full((120, 160, 3), 64, np.uint8)
    result = analyze(before, before, variant=Variant.PLAIN, detector=detector,
                     params=Params(working_long_side=160))
    np.testing.assert_array_equal(result.registration.homography, np.eye(3))
    assert result.registration.inlier_count == 0
    assert result.registration.inlier_ratio == 0
    assert result.low_confidence


@pytest.mark.parametrize("detector", list(FeatureDetector))
@pytest.mark.parametrize("sky_fraction,enabled", [(0.5, True), (1.0, True), (0.5, False)])
def test_registration_sky_detection_mask(monkeypatch, detector, sky_fraction, enabled):
    image = np.full((120, 160, 3), 40, np.uint8)
    image[:int(120 * sky_fraction)] = 220
    masks = []

    class Extractor:
        def detectAndCompute(self, gray, mask):
            masks.append(mask)
            return [], None

    factory = "SIFT_create" if detector == FeatureDetector.SIFT else "ORB_create"
    monkeypatch.setattr(cv2, factory, lambda **kwargs: Extractor())
    analyze(image, image, variant=Variant.PLAIN, detector=detector,
            params=Params(working_long_side=160, registration_sky_mask=enabled))
    assert len(masks) == 2
    for mask in masks:
        if not enabled or sky_fraction == 1:
            assert mask is None
        else:
            assert mask.dtype == np.uint8
            assert not mask[:40].any()
            assert (mask[80:] == 255).all()
