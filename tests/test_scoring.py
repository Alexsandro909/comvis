import numpy as np
from streetchange import score


def test_empty_masks_are_perfect():
    mask = np.zeros((2, 2), dtype=bool)
    result = score(mask, mask, ~mask, regions=[])
    assert (result.precision, result.recall, result.f1, result.iou) == (1, 1, 1, 1)
    assert result.hit_rate is None
    assert result.false_alarms == 0
