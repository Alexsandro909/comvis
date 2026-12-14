import numpy as np
import pytest

from streetchange import Direction, FeatureDetector, Params, Variant, analyze, load_params
from tests.synth import adjust_brightness, adjust_gamma, paste_square, shadow, textured_scene, warp


@pytest.mark.parametrize("detector", list(FeatureDetector))
@pytest.mark.parametrize("square", ["white", "textured", "black"])
def test_robust_localizes_a_square_after_registration(detector, square):
    before = textured_scene()
    homography = np.array([[1.0, 0, 38], [0, 1.0, -24], [0, 0, 1.0]])
    color = (0, 0, 0) if square == "black" else (230, 230, 230)
    changed = paste_square(before, 230, 180, 60, color)
    if square == "textured":
        texture = textured_scene(60, 60, seed=1)
        changed[180:240, 230:290] = np.clip(texture.astype(np.int16) * 2 + (0, 0, 55), 0, 255)
    after = warp(changed, homography)

    result = analyze(before, after, variant=Variant.ROBUST, detector=detector,
                     # Random green pixels are not vegetation in this cue test.
                     params=Params(working_long_side=640, nuisance_mask=False))

    assert result.detector == detector
    assert not result.low_confidence
    assert len(result.regions) == 1
    x, y, width, height = result.regions[0].bbox
    np.testing.assert_allclose((x, y, x + width, y + height), (230, 180, 290, 240), atol=5)
    assert 2 / 3 <= result.regions[0].score <= 1
    assert not result.mask[~result.valid].any()


@pytest.mark.parametrize("adjust", [
    pytest.param(lambda image: adjust_brightness(image, offset=45), id="brightness"),
    pytest.param(lambda image: adjust_gamma(image, gamma=0.65), id="gamma"),
])
def test_robust_ignores_global_lighting_changes(adjust):
    before = textured_scene(seed=1)
    for x in range(80, 560, 12):
        before[80:380, x:x + 6] = (15, 20, 230)
    after = adjust(before)

    result = analyze(before, after, params=Params(working_long_side=640))

    assert result.regions == []
    assert not result.mask.any()


def test_robust_ignores_a_strong_red_shadow_across_the_hue_boundary():
    before = textured_scene()
    red = np.random.default_rng(42).integers(140, 241, (180, 220), dtype=np.uint8)
    before[130:310, 180:400] = np.stack((red // 12, red // 12 + 1, red), axis=-1)
    after = shadow(before, [(180, 130), (399, 130), (399, 309), (180, 309)], strength=0.94)
    # A slight blue cast moves the shadow's red hue from 0 to the high 170s.
    after[130:310, 180:400, 0] = after[130:310, 180:400, 1] + 1

    result = analyze(before, after, params=Params(working_long_side=640))
    without_suppression = analyze(
        before, after, params=Params(working_long_side=640, shadow_min_value_drop=1.0)
    )
    without_hue_tolerance = analyze(
        before, after, params=Params(working_long_side=640, shadow_hue_tolerance=0)
    )

    assert without_suppression.mask[150:290, 200:380].any()
    assert without_hue_tolerance.mask[150:290, 200:380].any()
    assert result.regions == []
    assert not result.mask.any()


def test_robust_ignores_a_one_pixel_residual_shift():
    before = textured_scene()
    after = before.copy()
    after[100:350, 180:440] = before[100:350, 179:439]

    # Keep the residual shift fixed: RootSIFT can otherwise register it away.
    result = analyze(before, after, homography=np.eye(3),
                     params=Params(working_long_side=640, nuisance_mask=False))
    without_tolerance = analyze(
        before, after, homography=np.eye(3),
        params=Params(working_long_side=640, robust_search_radius=0, nuisance_mask=False)
    )

    assert without_tolerance.regions
    assert not result.low_confidence
    assert result.regions == []
    assert not result.mask.any()


@pytest.mark.parametrize("detector", list(FeatureDetector))
def test_robust_ignores_warp_borders_on_an_unchanged_pair(detector):
    before = textured_scene()
    before[:, :90] = 240
    after = warp(before, np.array([[1.0, 0, 38.25], [0, 1.0, -24.25], [0, 0, 1.0]]))

    result = analyze(before, after, detector=detector, params=Params(working_long_side=640))

    assert not result.low_confidence
    assert not result.valid[:, :39].any()
    assert not result.valid[-26:].any()
    assert result.regions == []
    assert not result.mask.any()


def test_robust_excludes_the_overlap_seam_with_a_residual_shift():
    before = textured_scene()
    before[100:300, :100] = (20, 110, 205)
    before[100:300, 40:44] = (210, 100, 30)
    shifted = before.copy()
    shifted[100:300, :100] = before[100:300, 2:102]
    homography = np.array([[1.0, 0, 38], [0, 1.0, -24], [0, 0, 1.0]])

    result = analyze(before, warp(shifted, homography), detector=FeatureDetector.ORB,
                     params=Params(working_long_side=640))

    assert not result.low_confidence
    assert result.valid[:, 41:46].any()
    assert not result.mask[:, :46].any()


@pytest.mark.parametrize("detector", list(FeatureDetector))
@pytest.mark.parametrize(("panel_offset", "brightness_offset"), [(165, 45), (-35, -50)])
def test_robust_ignores_brightness_clipping(detector, panel_offset, brightness_offset):
    before = textured_scene()
    panel = np.s_[90:390, 100:540]
    before[panel] = adjust_brightness(before[panel], offset=panel_offset)
    after = adjust_brightness(before, offset=brightness_offset)

    result = analyze(before, after, detector=detector, params=Params(working_long_side=640))

    assert not result.low_confidence
    assert result.valid[panel].all()
    assert result.regions == []
    assert not result.mask.any()

def test_robust_reports_a_new_textured_square_as_appeared():
    before = textured_scene()
    before[160:260, 210:310] = 45
    changed = before.copy()
    texture = textured_scene(60, 60, seed=1).astype(np.int16)
    changed[180:240, 230:290] = np.clip(texture * 2 + (0, 0, 55), 0, 255)
    homography = np.array([[1.0, 0, 38], [0, 1.0, -24], [0, 0, 1.0]])
    after = warp(changed, homography)

    result = analyze(before, after, variant=Variant.ROBUST, detector=FeatureDetector.SIFT,
                     params=Params(working_long_side=640))

    assert not result.low_confidence
    square_region = max(result.regions, key=lambda region: region.area)
    np.testing.assert_allclose(square_region.bbox, (230, 180, 60, 60), atol=3)
    assert square_region.direction == Direction.APPEARED


def test_robust_keeps_a_real_square_after_global_darkening():
    before = textured_scene(320, 240)
    before[75:165, 115:205, 0] = 53
    changed = paste_square(before, 130, 90, 60, (53, 165, 215))
    after = adjust_brightness(changed, offset=-50)

    # Isolate photometric correction from random green synthetic texture.
    result = analyze(before, after, homography=np.eye(3),
                     params=Params(working_long_side=320, nuisance_mask=False))

    assert len(result.regions) == 1
    np.testing.assert_allclose(result.regions[0].bbox, (130, 90, 60, 60), atol=3)
    assert result.mask[95:145, 135:185].mean() > 0.5

@pytest.mark.parametrize("detector", list(FeatureDetector))
@pytest.mark.parametrize("reversed_pair", [False, True])
def test_robust_ignores_a_shadow_in_either_photo(detector, reversed_pair):
    before = textured_scene(1024, 768)
    red = np.random.default_rng(42).integers(140, 241, (360, 420), dtype=np.uint8)
    before[210:570, 290:710] = np.stack((red // 12, red // 12 + 1, red), axis=-1)
    after = shadow(before, [(290, 210), (709, 210), (709, 569), (290, 569)], strength=0.94)
    after[210:570, 290:710, 0] = after[210:570, 290:710, 1] + 1
    if reversed_pair:
        before, after = after, before

    result = analyze(before, after, detector=detector, params=load_params(Variant.ROBUST))

    assert not result.low_confidence
    assert not result.regions
