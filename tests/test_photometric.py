import numpy as np
import pytest
from streetchange.perturb import photometric


@pytest.mark.parametrize('kind', ['brightness', 'gamma', 'shadow'])
def test_photometric_strength_controls_nuisance(kind):
    image = np.full((80, 100, 3), 128, dtype=np.uint8)
    unchanged = photometric(image, kind, 0)
    mild = photometric(image, kind, 0.5)
    strong = photometric(image, kind, 1)
    assert np.array_equal(unchanged, image)
    assert strong.shape == image.shape and strong.dtype == image.dtype
    assert np.abs(strong.astype(float) - image).mean() > np.abs(mild.astype(float) - image).mean() > 0


def test_shadow_leaves_colours_outside_its_footprint_unchanged():
    image = np.random.default_rng(42).integers(20, 230, (80, 100, 3), dtype=np.uint8)
    result = photometric(image, "shadow", 1)

    np.testing.assert_array_equal(result[:, -10:], image[:, -10:])
    assert result[:, :10].mean() < 0.5 * image[:, :10].mean()
