from dataclasses import replace

import numpy as np
import pytest

from streetchange import Params, analyze
from streetchange._nuisance import sky_mask, vegetation_mask


def test_sky_mask_requires_smooth_top_connected_pixels():
    image = np.full((120, 160, 3), 40, np.uint8)
    image[:50] = 220
    image[80:110, 50:110] = 220
    mask = sky_mask(image)
    assert mask.dtype == bool
    assert mask[:40].all()
    assert not mask[85:105, 60:100].any()
    rng = np.random.default_rng(0)
    image[:50] = rng.integers(125, 256, (50, 160, 1), dtype=np.uint8)
    assert not sky_mask(image)[:40].any()


def test_vegetation_mask_finds_green_patch():
    image = np.full((120, 160, 3), 64, np.uint8)
    image[30:90, 40:120] = (35, 180, 40)
    mask = vegetation_mask(image)
    assert mask.dtype == bool
    assert mask[35:85, 45:115].all()
    assert not mask[:20].any()


@pytest.mark.parametrize("kind", ["sky", "vegetation"])
def test_robust_clears_only_nuisance_present_in_both(monkeypatch, kind):
    # Isolate the post-comparison gate from the independent change-cue thresholds.
    before = np.full((120, 160, 3), 40, np.uint8)
    before[:60] = (220, 220, 220) if kind == "sky" else (30, 180, 40)
    after = before.copy()
    after[15:45, 40:80] = (240, 240, 240) if kind == "sky" else (40, 230, 30)
    change = np.zeros(before.shape[:2], bool)
    change[15:45, 40:80] = True
    monkeypatch.setattr("streetchange.analysis.compare_robust",
                        lambda *args: (change.copy(), change.astype(np.float32)))
    params = Params(working_long_side=160, min_region_area=10)
    masked = analyze(before, after, params=params, homography=np.eye(3))
    unmasked = analyze(before, after, params=replace(params, nuisance_mask=False), homography=np.eye(3))
    assert not masked.mask.any()
    assert not masked.regions
    np.testing.assert_array_equal(unmasked.mask, change)
    assert len(unmasked.regions) == 1
    # Structure replacing sky/vegetation must remain eligible as a Change.
    after[:60] = (20, 20, 100)
    changed = analyze(before, after, params=params, homography=np.eye(3))
    np.testing.assert_array_equal(changed.mask, change)
