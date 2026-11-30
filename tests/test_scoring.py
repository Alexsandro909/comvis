import numpy as np
import pytest

from streetchange import Analysis, ChangeRegion, Params, Scores, Variant, corner_error, score


@pytest.mark.parametrize(
    ("pred", "gt", "expected"),
    [
        (False, False, (1, 1, 1, 1)),
        (True, True, (1, 1, 1, 1)),
        (False, True, (0, 0, 0, 0)),
        (True, False, (0, 0, 0, 0)),
    ],
)
def test_pixel_score_zero_division(pred, gt, expected):
    result = score(np.array([[pred]]), np.array([[gt]]), np.ones((1, 1), bool), regions=[])
    assert (result.precision, result.recall, result.f1, result.iou) == expected
    assert result.hit_rate == (0 if gt else None)


def test_regions_score_actual_pixels_inside_both_valid_masks():
    gt = np.array([[1, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 1]], bool)
    mask = np.array([[1, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0]], bool)
    valid = np.ones_like(gt)
    valid[0, 3] = False
    analysis_valid = np.ones_like(gt)
    analysis_valid[2, 3] = False
    regions = [
        ChangeRegion((0, 0, 1, 1), 1, 1, np.ones((1, 1), bool)),
        ChangeRegion((2, 0, 2, 2), 2, 1, np.array([[0, 1], [0, 1]], bool)),
    ]
    analysis = Analysis(
        variant=Variant.BASELINE, detector=None, before=np.zeros((3, 4, 3), np.uint8),
        warped_after=np.zeros((3, 4, 3), np.uint8), mask=mask, valid=analysis_valid,
        regions=regions, low_confidence=False, scale=1, runtime_s=0, params=Params(),
    )
    assert score(analysis, gt, valid) == Scores(0.5, 0.5, 0.5, 1 / 3, 1, 1, 1, 1.0, 0)
    labels = np.array([[10, 0, 0, 20], [0, 30, 0, 0], [0, 0, 0, 40]], np.uint16)
    assert score(analysis, gt, valid, gt_instances=labels).hit_rate == 0.5
    with pytest.raises(ValueError, match="shape"):
        score(analysis, gt, valid[:1])


@pytest.mark.parametrize("use_instance_map", [False, True])
def test_hit_rate_excludes_instances_without_valid_pixels(use_instance_map):
    gt = np.array([[1, 0, 1]], bool)
    labels = np.array([[10, 0, 20]]) if use_instance_map else None
    regions = [ChangeRegion((0, 0, 1, 1), 1, 1, np.ones((1, 1), bool))]
    pred = np.array([[1, 0, 0]], bool)
    partly_valid = np.array([[1, 1, 0]], bool)
    result = score(pred, gt, partly_valid, regions=regions, gt_instances=labels)
    assert result.hit_rate == 1.0
    result = score(pred, gt, np.zeros_like(gt), regions=regions, gt_instances=labels)
    assert result.hit_rate is None


def test_region_bounding_box_is_not_scored_as_coverage():
    gt = np.array([[1, 0], [0, 0]], bool)
    pred = ~gt
    region = ChangeRegion((0, 0, 2, 2), 3, 1, pred)
    result = score(pred, gt, np.ones_like(gt), regions=[region])
    assert (result.hit_rate, result.false_alarms) == (0.0, 1)


def test_corner_error_uses_after_corners_and_inclusive_threshold():
    identity = np.eye(3)
    translation = identity.copy()
    translation[:2, 2] = [3, 4]
    stretch = np.diag([2, 1, 1])
    assert corner_error(identity, identity, (11, 3)) == (0.0, True)
    assert corner_error(translation, identity, (11, 3)) == (5.0, True)
    assert corner_error(stretch, identity, (11, 3), threshold_px=4.9) == (5.0, False)
