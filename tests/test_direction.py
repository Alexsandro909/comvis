import numpy as np

from streetchange import Direction, Params, Variant, analyze
from tests.synth import paste_square


def test_square_appeared():
    before = np.zeros((128, 128, 3), dtype=np.uint8)
    after = paste_square(before, 30, 30, 60)
    result = analyze(before, after, variant=Variant.BASELINE, params=Params(working_long_side=128))
    assert len(result.regions) == 1
    assert result.regions[0].direction == Direction.APPEARED
