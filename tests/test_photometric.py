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
