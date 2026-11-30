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


def test_experiment_scores_failed_registration():
    from streetchange.geometric_experiment import evaluate_view

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    rows = evaluate_view(image, "example", magnitudes={"translation": [0]})
    assert len(rows) == 2
    assert all(not row["success"] and np.isinf(row["corner_error_px"]) for row in rows)


def test_identity_registration_has_near_zero_corner_error():
    from streetchange.geometric_experiment import evaluate_view

    rows = evaluate_view(textured_scene(), "scene", magnitudes={"translation": [0], "rotation": [0], "scale": [1]})
    assert len(rows) == 6
    assert all(row["success"] and row["corner_error_px"] < 0.1 for row in rows)


def test_sample_includes_twenty_from_each_dataset_reproducibly():
    from streetchange.geometric_experiment import sample_pairs

    candidates = {name: [f"pair-{i}" for i in range(30)] for name in ("pscd", "vlcmucd")}
    sample = sample_pairs(candidates)
    assert len(sample) == 40
    assert sum(dataset == "pscd" for dataset, _ in sample) == 20
    assert sample == sample_pairs(candidates)
    assert len(sample_pairs(candidates, sample_size=2)) == 4
