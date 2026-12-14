import numpy as np

from streetchange import Direction, Variant, analyze
from tests.synth import paste_square, textured_scene


def test_baseline_reports_the_pasted_square():
    before = textured_scene(1024, 640)
    after = paste_square(before, 227, 173, 80)

    analysis = analyze(before, after, variant=Variant.BASELINE)

    assert len(analysis.regions) == 1
    region = analysis.regions[0]
    x, y, width, height = region.bbox
    assert abs(x - 227) <= 2
    assert abs(y - 173) <= 2
    assert abs(x + width - 307) <= 2
    assert abs(y + height - 253) <= 2
    assert region.area >= 6_300
    assert 0.0 < region.score <= 1.0
    assert region.direction == Direction.APPEARED
    assert analysis.mask.dtype == np.bool_
    assert np.array_equal(analysis.mask[y:y + height, x:x + width], region.mask)
    assert analysis.mask.sum() == region.area
    assert analysis.valid.dtype == np.bool_
    assert analysis.valid.all()
    assert analysis.detector is None
    assert analysis.registration is None
    assert analysis.suppressed == []
    assert analysis.low_confidence is False


def test_baseline_reports_no_change_for_an_identical_image_pair():
    before = textured_scene(400, 640)

    analysis = analyze(before, before.copy(), variant=Variant.BASELINE)

    assert analysis.before.shape == (1024, 640, 3)
    assert analysis.warped_after.shape == analysis.before.shape
    assert analysis.scale == 0.625
    assert analysis.regions == []
    assert not analysis.mask.any()

