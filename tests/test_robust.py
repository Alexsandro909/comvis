import numpy as np
import pytest

from streetchange import FeatureDetector, Params, Variant, analyze
from tests.synth import adjust_brightness, adjust_gamma, paste_square, shadow, textured_scene, warp


@pytest.mark.parametrize("detector", list(FeatureDetector))
def test_robust_localizes_a_square_after_registration(detector):
    before = textured_scene()
    homography = np.array([[1.0, 0, 38], [0, 1.0, -24], [0, 0, 1.0]])
    after = warp(paste_square(before, 230, 180, 60), homography)

    result = analyze(before, after, variant=Variant.ROBUST, detector=detector,
                     params=Params(working_long_side=640))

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
    before = textured_scene()
    after = adjust(before)

    result = analyze(before, after, params=Params(working_long_side=640))

    assert result.regions == []
    assert not result.mask.any()


def test_robust_ignores_a_local_shadow():
    before = textured_scene()
    after = shadow(before, [(155, 120), (400, 180), (350, 360), (90, 300)])

    result = analyze(before, after, params=Params(working_long_side=640))

    assert result.regions == []
    assert not result.mask.any()
