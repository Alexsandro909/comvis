import cv2
import numpy as np
import pytest

from streetchange import Direction, FeatureDetector, Params, Variant, analyze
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
    before[:, :90] = 240
    after = warp(before, np.array([[1.0, 0, 38.25], [0, 1.0, -24.25], [0, 0, 1.0]]))
    params = Params(working_long_side=640, blur_ksize=25)

    baseline = analyze(before, after, variant=Variant.BASELINE, params=params)
    plain = analyze(before, after, variant=Variant.PLAIN, detector=detector, params=params)

    assert baseline.regions
    assert not plain.low_confidence
    assert not plain.valid[:, :39].any()
    assert not plain.valid[-26:].any()
    assert plain.valid[8:450, 44:-8].all()
    assert plain.regions == []
    assert not plain.mask.any()

    # With no extra erosion, pixels blended with padding must still be invalid.
    untrimmed = analyze(before, after, variant=Variant.PLAIN, detector=detector,
                        params=Params(working_long_side=640, border_erode_px=0))
    margin = np.s_[30:430, :80]
    brightness = untrimmed.warped_after[margin][..., 0]
    partially_covered = (brightness > 0) & (brightness < 240)
    assert partially_covered.any()
    assert not untrimmed.valid[margin][partially_covered].any()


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


@pytest.mark.parametrize("variant", [Variant.BASELINE, Variant.PLAIN])
def test_analysis_drops_small_and_thin_regions_from_the_mask(variant):
    before = np.full((240, 320, 3), 64, dtype=np.uint8)
    after = paste_square(paste_square(before, 40, 40, 7), 100, 70, 40)
    after[150:152, 20:170] = 230
    params = Params(working_long_side=320, blur_ksize=1, morph_ksize=1)

    result = analyze(before, after, variant=variant, params=params)

    assert [region.bbox for region in result.regions] == [(100, 70, 40, 40)]
    assert result.mask.sum() == 1600

    smaller = analyze(before, after, variant=variant,
                      params=Params(working_long_side=320, min_region_area=40, blur_ksize=1, morph_ksize=1))
    assert {region.area for region in smaller.regions} == {49, 1600}
    assert smaller.mask.sum() == 1649


@pytest.mark.parametrize("detector", list(FeatureDetector))
def test_plain_direction_uses_warped_after(detector):
    before = textured_scene()
    # The square and its translated position both lie on plain background.
    before[125:290, 145:460] = 30
    changed = paste_square(before, 280, 180, 60, (150, 150, 150))
    changed[185:235, 285:335:8] = 255
    homography = np.array([[1.0, 0, 95], [0, 1.0, -24], [0, 0, 1.0]])
    after = warp(changed, homography)

    result = analyze(before, after, variant=Variant.PLAIN, detector=detector,
                     params=Params(working_long_side=640))

    assert not result.low_confidence
    assert len(result.regions) == 1
    region = result.regions[0]
    np.testing.assert_allclose(region.bbox, (280, 180, 60, 60), atol=2)
    assert region.direction == Direction.APPEARED


@pytest.mark.parametrize("detector", list(FeatureDetector))
def test_plain_direction_ignores_invalid_boundary(detector):
    before = textured_scene()
    before[:, :180] = 30
    changed = before.copy()
    # A smooth brightness transition crosses the overlap margin.
    columns = np.arange(180)
    rise = 60 + 150 / (1 + np.exp(-(columns - 46) / 2.5))
    brightness = 30 + rise * np.clip((155 - columns) / 40, 0, 1)
    changed[:, :180] = brightness.astype(np.uint8)[None, :, None]
    homography = np.array([[1.0, 0, 38], [0, 1.0, 0], [0, 0, 1.0]])
    after = warp(changed, homography)

    result = analyze(before, after, variant=Variant.PLAIN, detector=detector,
                     params=Params(working_long_side=640, direction_canny_high=100))

    assert not result.low_confidence
    assert len(result.regions) == 1
    assert result.regions[0].direction == Direction.MODIFIED

@pytest.mark.parametrize("detector", list(FeatureDetector))
def test_plain_direction_excludes_edges_seeded_outside_overlap(detector):
    before = textured_scene()
    columns = np.arange(180)
    fade = np.clip((155 - columns) / 40, 0, 1)
    # Only the part of this edge outside the overlap is strong enough to
    # seed Canny. Hysteresis can otherwise follow it into the Change Region.
    contrast = 25 + 100 * np.clip((32 - columns) / 8, 0, 1)
    lower_half = (np.arange(before.shape[0]) >= 240)[:, None]
    before[:, :180] = (30 + contrast * fade * lower_half).astype(np.uint8)[..., None]
    changed = before.copy()
    changed[:, :180] = (30 + 150 * fade).astype(np.uint8)[None, :, None]
    homography = np.array([[1.0, 0, 38], [0, 1.0, 0], [0, 0, 1.0]])
    after = warp(changed, homography)

    result = analyze(before, after, variant=Variant.PLAIN, detector=detector,
                     params=Params(working_long_side=640, direction_floor=0.001))

    assert not result.low_confidence
    assert len(result.regions) == 1
    assert result.regions[0].direction == Direction.MODIFIED
