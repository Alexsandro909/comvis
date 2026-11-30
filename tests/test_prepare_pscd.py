import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_pscd.py"


def write(root, folder, image, index=0):
    directory = root / folder
    directory.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(directory / f"{index:08}.png"), image)


def prepare(data):
    subprocess.run(
        [sys.executable, str(SCRIPT)],
        env={**os.environ, "STREETCHANGE_DATA": str(data)},
        check=True,
    )
    return data / "prepared" / "pscd"


def test_prepares_eight_rectilinear_views_with_aligned_masks(tmp_path):
    raw = tmp_path / "raw" / "PSCD" / "incomplete" / "complete"
    height, width = 180, 360
    latitude = (90 - np.arange(height) - 0.5)[:, None]
    longitude = (np.arange(width) - 179.5)[None, :]
    # A ray crossing the horizontal plane y/z = tan(15°) appears on a
    # straight horizontal line in a pinhole View pointing at longitude zero.
    above_plane = np.tan(np.deg2rad(latitude)) > np.cos(np.deg2rad(longitude)) * np.tan(np.deg2rad(15))
    mask = above_plane.astype(np.uint8) * 255
    for folder in ("t0", "t1"):
        write(raw, folder, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    write(raw, "mask", mask)

    prepared = prepare(tmp_path)
    split = json.loads((prepared / "split.json").read_text())
    assert len(split) == 8
    assert set(split.values()) == {"train"}
    views = {
        json.loads((pair / "meta.json").read_text())["heading_deg"]: pair
        for pair in (prepared / "pairs").iterdir()
    }
    assert set(views) == set(range(0, 360, 45))
    pair = views[0]
    before = cv2.imread(str(pair / "before.png"))
    gt = cv2.imread(str(pair / "gt.png"), cv2.IMREAD_GRAYSCALE)
    assert before.shape == (768, 1024, 3)
    assert set(np.unique(gt)) == {0, 255}
    edge_rows = (gt[:, [80, 256, 512, 768, 944]] == 255).sum(axis=0)
    np.testing.assert_allclose(edge_rows, 247, atol=6)
    assert np.mean((before[:, :, 0] > 127) == (gt != 0)) > 0.99
