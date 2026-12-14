import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from streetchange.datasets import available_datasets, list_pairs, load_pair


def test_prepares_binary255_release_and_loads_image_pairs(tmp_path, monkeypatch):
    monkeypatch.setenv("STREETCHANGE_DATA", str(tmp_path))
    assert available_datasets() == []
    raw = tmp_path / "raw" / "VL-CMU-CD" / "VL-CMU-CD-binary255"
    before = np.full((2, 2, 3), (10, 20, 30), np.uint8)
    after = np.full((2, 2, 3), (40, 50, 60), np.uint8)
    mask = np.array([[0, 127], [128, 255]], np.uint8)
    for release_split, stem in [
        ("train", "001_1_00_0"),
        ("train", "001_1_01_0"),
        ("train", "001_1_02_90"),
        ("test", "099_2_00_0"),
    ]:
        for folder, image in [("t0", before), ("t1", after), ("mask", mask)]:
            directory = raw / release_split / folder
            directory.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(directory / f"{stem}.png"), image)

    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_vlcmucd.py"
    subprocess.run([sys.executable, str(script)], env=os.environ.copy(), check=True)

    assert available_datasets() == ["vlcmucd"]
    assert list_pairs("vlcmucd") == ["001_1_00", "001_1_01", "099_2_00"]
    assert list_pairs("vlcmucd", "dev") == ["001_1_00", "001_1_01"]
    assert list_pairs("vlcmucd", "test") == ["099_2_00"]
    assert list_pairs("vlcmucd", "train") == []
    prepared = tmp_path / "prepared" / "vlcmucd"
    assert json.loads((prepared / "split.json").read_text()) == {
        "001_1_00": "dev", "001_1_01": "dev", "099_2_00": "test",
    }
    pair = load_pair("vlcmucd", "001_1_00")
    assert (pair.dataset, pair.pair_id, pair.meta["location"]) == ("vlcmucd", "001_1_00", "001")
    np.testing.assert_array_equal(pair.before, before)
    np.testing.assert_array_equal(pair.after, after)
    np.testing.assert_array_equal(pair.gt, [[False, False], [True, True]])
    assert pair.gt.dtype == pair.valid.dtype == bool
    assert pair.valid.all()
    assert pair.instances is None

    pair_dir = prepared / "pairs" / pair.pair_id
    labels = np.array([[0, 0], [1234, 1234]], np.uint16)
    assert cv2.imwrite(str(pair_dir / "instances.png"), labels)
    instances = load_pair("vlcmucd", pair.pair_id).instances
    assert instances.dtype == np.uint16
    np.testing.assert_array_equal(instances, labels)
