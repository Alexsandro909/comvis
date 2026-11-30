import numpy as np

from streetchange import corner_error
from streetchange.perturb import geometric
from tests.synth import textured_scene


def test_zero_translation_preserves_image_and_homography():
    before = textured_scene()
    after, h_true = geometric(before, "translation", 0)
    assert np.array_equal(after, before)
    assert corner_error(h_true, np.eye(3), (640, 480))[0] == 0
