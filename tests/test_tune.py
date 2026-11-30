import json
import os
from pathlib import Path
import subprocess
import sys
from dataclasses import replace

import cv2
import numpy as np
import pytest

from streetchange import FeatureDetector, Params, TransientBox, TransientKind, Variant, analyze, load_params, score
from tests.synth import paste_square, textured_scene, warp


@pytest.mark.parametrize("variant", list(Variant))
def test_cached_tuning_predictions_and_f1_match_analysis(variant):
    from scripts.tune import _candidate_predictions
    from streetchange.analysis import _prepare_pair

    class FixedDetector:
        def detect(self, image):
            return [TransientBox((370, 85, 90, 100), TransientKind.PERSON)]

    before = textured_scene()
    after = paste_square(before, 230, 180, 60)
    after = paste_square(after, 385, 105, 60)
    after = warp(after, np.array([[1., 0., 18.], [0., 1., -12.], [0., 0., 1.]]))
    gt = np.zeros(before.shape[:2], bool)
    gt[180:240, 230:290] = True
    annotated = np.ones_like(gt)
    annotated[:190, :] = False
    defaults = Params(working_long_side=640)
    if variant == Variant.ROBUST:
        candidates = [
            replace(defaults, robust_gradient_floor=0.12, min_region_area=45),
            replace(defaults, morph_ksize=5, robust_chroma_floor=12, min_region_area=180),
        ]
    else:
        candidates = [
            replace(defaults, diff_threshold=45, blur_ksize=1, min_region_area=45),
            replace(defaults, morph_ksize=5, min_region_area=180),
        ]
    feature = FeatureDetector.SIFT
    prepared = _prepare_pair(before, after, None if variant == Variant.BASELINE else feature, defaults)
    transient = FixedDetector()
    boxes = transient.detect(prepared.before) + transient.detect(prepared.warped_after) if variant == Variant.ROBUST else ()
    predictions = _candidate_predictions(candidates, variant, prepared, gt, annotated, boxes)
    for params, (mask, f1) in zip(candidates, predictions, strict=True):
        result = analyze(before, after, variant=variant, detector=feature, params=params,
                         transient_detector=transient)
        assert result.mask.any()
        if variant == Variant.ROBUST and params == candidates[0]:
            assert result.suppressed
        np.testing.assert_array_equal(mask, result.mask)
        assert f1 == score(result, gt, annotated).f1


def test_robust_tuning_uses_two_votes_for_every_candidate():
    from scripts.tune import _grids

    assert {p.robust_min_votes for p in _grids(Params())[Variant.ROBUST]} == {2}


@pytest.mark.parametrize("filter_dataset", [False, True])
def test_tune_selects_dev_settings_shared_by_both_detectors(tmp_path, monkeypatch, filter_dataset):
    data = tmp_path / "data"
    prepared = data / "prepared" / "synthetic"
    pair = prepared / "pairs" / "dev-square"
    pair.mkdir(parents=True)
    before = np.zeros((256, 256, 3), dtype=np.uint8)
    after = np.full_like(before, 35)
    after[64:192, 64:192] = 180
    gt = np.zeros(before.shape[:2], dtype=np.uint8)
    gt[64:192, 64:192] = 255
    for name, image in {
        "before": before, "after": after, "gt": gt, "valid": np.full_like(gt, 255)
    }.items():
        assert cv2.imwrite(str(pair / f"{name}.png"), image)
    (pair / "meta.json").write_text("{}", encoding="utf-8")
    # This test Image Pair has no files, so reading it would fail the command.
    (prepared / "split.json").write_text(
        '{"dev-square": "dev", "poison": "test"}', encoding="utf-8"
    )
    backup = prepared.with_name(".synthetic-backup")
    backup.mkdir()
    (backup / "split.json").write_text('{"poison": "dev"}', encoding="utf-8")
    args = []
    if filter_dataset:
        excluded = prepared.with_name("excluded")
        excluded.mkdir()
        (excluded / "split.json").write_text('{"poison": "dev"}', encoding="utf-8")
        args = ["--dataset", "synthetic"]
    script = Path(__file__).resolve().parents[1] / "scripts" / "tune.py"
    result = subprocess.run(
        [sys.executable, str(script), *args], cwd=tmp_path,
        env={**os.environ, "STREETCHANGE_DATA": str(data)}, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    monkeypatch.chdir(tmp_path)
    payload = json.loads(Path("params/tuned.json").read_text(encoding="utf-8"))
    assert payload["_meta"]["split"] == "dev"
    assert payload["_meta"]["sample_size"] == {"synthetic": 1}
    assert set(payload) == {"_meta", "baseline", "plain", "robust"}
    for variant in (Variant.BASELINE, Variant.PLAIN):
        assert load_params(variant).diff_threshold > 35
        assert payload["_meta"]["dev_f1"][variant]["tuned"] > 0.98
    for variant in (Variant.PLAIN, Variant.ROBUST):
        for detector in FeatureDetector:
            assert analyze(before, after, variant=variant, detector=detector).params == load_params(variant)
