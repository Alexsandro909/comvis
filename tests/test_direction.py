import numpy as np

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


def test_striped_square_is_modified_in_both_orders():
    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    solid = paste_square(blank, 30, 30, 60, (60, 60, 60))
    striped = paste_square(blank, 30, 30, 60, (150, 150, 150))
    for x in range(34, 90, 8):
        striped[30:90, x:x + 3] = 255
    for before, after in ((solid, striped), (striped, solid)):
        result = analyze(before, after, variant=Variant.BASELINE, params=Params(working_long_side=128))
        assert len(result.regions) == 1
        assert result.regions[0].direction == Direction.MODIFIED



def test_large_sparse_square_appears_and_disappears():
    blank = np.zeros((1024, 1024, 3), dtype=np.uint8)
    square = paste_square(blank, 300, 300, 350, (130, 130, 130))
    square[310:640, 460:480] = 240
    for before, after, expected in (
        (blank, square, Direction.APPEARED),
        (square, blank, Direction.DISAPPEARED),
    ):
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
