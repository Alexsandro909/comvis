import numpy as np
import pytest

from streetchange import Params, Variant, analyze


@pytest.mark.parametrize("variant", list(Variant))
@pytest.mark.parametrize("shift", [8, 40])
def test_analysis_uses_fixed_working_homography(variant, shift):
    before = np.full((48, 64, 3), 90, dtype=np.uint8)
    after = before.copy()
    after[12:24, 4:16] = 150
    matrix = np.array([[1., 0., shift], [0., 1., 0.], [0., 0., 1.]], dtype=np.float32)
    result = analyze(before, after, variant=variant, homography=matrix,
                     params=Params(working_long_side=64, border_erode_px=2))

    if variant == Variant.BASELINE:
        assert result.registration is None
        assert result.valid.all()
        np.testing.assert_array_equal(result.warped_after, after)
        return

    quality = result.registration
    assert quality.homography.dtype == np.float64
    np.testing.assert_array_equal(quality.homography, matrix)
    assert (quality.inlier_count, quality.inlier_ratio) == (0, 0.0)
    assert quality.overlap == (64 - shift) / 64
    assert result.low_confidence == (shift == 40)
    assert not result.valid[:, :shift + 2].any()
    assert result.valid[2:-2, shift + 2:-2].all()
    np.testing.assert_array_equal(result.warped_after[:, shift:], after[:, :-shift])


@pytest.mark.parametrize("matrix", [np.eye(2), np.full((3, 3), np.nan), np.full((3, 3), np.inf)])
def test_plain_rejects_invalid_fixed_homography(matrix):
    image = np.full((48, 64, 3), 90, dtype=np.uint8)

    with pytest.raises(ValueError, match="homography must be a finite 3x3 matrix"):
        analyze(image, image, variant=Variant.PLAIN, homography=matrix,
                params=Params(working_long_side=64))
