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


@pytest.mark.parametrize("detector", list(FeatureDetector))
def test_plain_excludes_warp_borders_on_an_unchanged_pair(detector):
    before = textured_scene()
    after = warp(before, np.array([[1.0, 0, 38], [0, 1.0, -24], [0, 0, 1.0]]))
    params = Params(working_long_side=640, border_erode_px=4)

    baseline = analyze(before, after, variant=Variant.BASELINE, params=params)
    plain = analyze(before, after, variant=Variant.PLAIN, detector=detector, params=params)

    assert baseline.regions
    assert not plain.low_confidence
    assert not plain.valid[:, :40].any()
    assert not plain.valid[-26:].any()
    assert plain.valid[8:450, 44:-8].all()
    assert plain.regions == []
    assert not plain.mask.any()


@pytest.mark.parametrize("detector", list(FeatureDetector))
def test_plain_uses_identity_and_reports_changes_when_registration_fails(detector):
    before = np.full((240, 320, 3), 64, dtype=np.uint8)
    after = paste_square(before, 110, 90, 45)
    params = Params(working_long_side=320, min_inliers=0, min_overlap=0)

    result = analyze(before, after, variant=Variant.PLAIN, detector=detector, params=params)

    assert result.low_confidence
    assert result.registration.inlier_count == 0
    assert result.registration.inlier_ratio == 0
    assert result.registration.overlap == 1
    np.testing.assert_array_equal(result.registration.homography, np.eye(3))
    np.testing.assert_array_equal(result.warped_after, after)
    assert len(result.regions) == 1
    np.testing.assert_allclose(result.regions[0].bbox, (110, 90, 45, 45), atol=2)


def test_plain_keeps_changes_when_registration_has_too_few_inliers():
    before = textured_scene()
    after = paste_square(before, 230, 180, 60)
    params = Params(working_long_side=640, max_features=200, min_inliers=201)

    result = analyze(before, after, variant=Variant.PLAIN, detector=FeatureDetector.ORB, params=params)

    assert 0 < result.registration.inlier_count < params.min_inliers
    assert result.low_confidence
    assert len(result.regions) == 1
