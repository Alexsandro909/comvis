import numpy as np
import pytest

from streetchange import Direction, Params, Variant, analyze
from tests.synth import paste_square


def test_square_appeared():
    before = np.zeros((128, 128, 3), dtype=np.uint8)
    after = paste_square(before, 30, 30, 60)
    result = analyze(before, after, variant=Variant.BASELINE, params=Params(working_long_side=128))
    assert len(result.regions) == 1
    assert result.regions[0].direction == Direction.APPEARED


def test_square_disappeared():
    after = np.zeros((128, 128, 3), dtype=np.uint8)
    before = paste_square(after, 30, 30, 60)
    result = analyze(before, after, variant=Variant.BASELINE, params=Params(working_long_side=128))
    assert len(result.regions) == 1
    assert result.regions[0].direction == Direction.DISAPPEARED


def test_square_modified():
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    before = paste_square(blank, 30, 30, 60, (120, 120, 120))
    after = paste_square(blank, 30, 30, 60, (230, 230, 230))
    result = analyze(before, after, variant=Variant.BASELINE, params=Params(working_long_side=128))
    assert len(result.regions) == 1
    assert result.regions[0].direction == Direction.MODIFIED


@pytest.mark.parametrize("reverse", [False, True])
def test_striped_square_is_modified_in_both_orders(reverse):
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    solid = paste_square(blank, 30, 30, 60, (60, 60, 60))
    striped = paste_square(blank, 30, 30, 60, (180, 180, 180))
    for x in range(34, 86, 12):
        striped[30:90, x:x + 3] = 255
    before, after = (striped, solid) if reverse else (solid, striped)
    # The threshold puts the square's faint outline just outside the Change Region.
    params = Params(working_long_side=128, diff_threshold=70)
    result = analyze(before, after, variant=Variant.BASELINE, params=params)
    assert len(result.regions) == 1
    assert result.regions[0].direction == Direction.MODIFIED


@pytest.mark.parametrize(("reverse", "expected"), [
    (False, Direction.APPEARED),
    (True, Direction.DISAPPEARED),
])
def test_large_sparse_square_appears_and_disappears(reverse, expected):
    blank = np.zeros((1024, 1024, 3), dtype=np.uint8)
    square = paste_square(blank, 300, 300, 350, (130, 130, 130))
    square[310:640, 460:480] = 240
    before, after = (square, blank) if reverse else (blank, square)
    result = analyze(before, after, variant=Variant.BASELINE)
    assert len(result.regions) == 1
    assert result.regions[0].direction == expected


def test_strip_at_image_edge_appears():
    before = np.zeros((400, 400, 3), dtype=np.uint8)
    after = before.copy()
    after[:3, 50:350] = 230
    result = analyze(before, after, variant=Variant.BASELINE,
                     params=Params(working_long_side=400))
    assert len(result.regions) == 1
    assert result.regions[0].direction == Direction.APPEARED

@pytest.mark.parametrize("reverse", [False, True])
def test_dense_stripes_modify_a_large_solid_square(reverse):
    blank = np.zeros((180, 180, 3), dtype=np.uint8)
    solid = paste_square(blank, 40, 40, 100, (60, 60, 60))
    striped = paste_square(blank, 40, 40, 100, (150, 150, 150))
    for x in range(44, 138, 8):
        striped[40:140, x:x + 3] = 255
    before, after = (striped, solid) if reverse else (solid, striped)
    result = analyze(before, after, variant=Variant.BASELINE,
                     params=Params(working_long_side=180))
    assert len(result.regions) == 1
    assert result.regions[0].direction == Direction.MODIFIED
