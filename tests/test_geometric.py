import numpy as np
import cv2
import pytest

from streetchange import corner_error
from streetchange.perturb import geometric
from tests.synth import textured_scene


def test_zero_translation_preserves_image_and_homography():
    before = textured_scene()
    after, h_true = geometric(before, "translation", 0)
    assert np.array_equal(after, before)
    assert corner_error(h_true, np.eye(3), (640, 480))[0] == 0


@pytest.mark.parametrize(("kind", "magnitude"), [("rotation", 0), ("scale", 1)])
def test_identity_perturbations(kind, magnitude):
    before = textured_scene()
    after, h_true = geometric(before, kind, magnitude)
    assert np.array_equal(after, before)
    assert corner_error(h_true, np.eye(3), (640, 480))[0] == 0


def test_translation_maps_after_corners_to_before():
    _, h_true = geometric(textured_scene(), "translation", 12)
    corners = np.float32([[[12, 0], [639, 479]]])
    assert np.allclose(cv2.perspectiveTransform(corners, h_true), [[[0, 0], [627, 479]]])


@pytest.mark.parametrize("factor", [0, -1])
def test_nonpositive_scale_is_rejected(factor):
    with pytest.raises(ValueError):
        geometric(textured_scene(), "scale", factor)
