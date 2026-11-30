import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from streetchange import FeatureDetector, Variant, analyze, load_params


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
