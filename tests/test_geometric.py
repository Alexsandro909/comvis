import builtins
import csv
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import cv2
import pytest

from streetchange import Params, corner_error
from streetchange.perturb import geometric
from tests.synth import textured_scene


def test_zero_translation_preserves_image_and_homography():
    before = textured_scene()
    after, h_true = geometric(before, "translation", 0)
    assert np.array_equal(after, before)
    assert corner_error(h_true, np.eye(3), (640, 480))[0] == 0


@pytest.mark.parametrize(("kind", "magnitude"), [("rotation", 0), ("scale", 1)])
def test_identity_perturbations(kind, magnitude):
    before = textured_scene()
    after, h_true = geometric(before, kind, magnitude)
    assert np.array_equal(after, before)
    assert corner_error(h_true, np.eye(3), (640, 480))[0] == 0


def test_translation_maps_after_corners_to_before():
    _, h_true = geometric(textured_scene(), "translation", 12)
    corners = np.float32([[[12, 0], [639, 479]]])
    assert np.allclose(cv2.perspectiveTransform(corners, h_true), [[[0, 0], [627, 479]]])


@pytest.mark.parametrize("factor", [0, -1])
def test_nonpositive_scale_is_rejected(factor):
    with pytest.raises(ValueError):
        geometric(textured_scene(), "scale", factor)


def test_experiment_scores_failed_registration():
    from streetchange.geometric_experiment import evaluate_view

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    rows = evaluate_view(image, "example", magnitudes={"translation": [0]})
    assert len(rows) == 2
    assert all(not row["success"] and np.isinf(row["corner_error_px"]) for row in rows)


def test_identity_registration_has_near_zero_corner_error():
    from streetchange.geometric_experiment import evaluate_view

    rows = evaluate_view(textured_scene(), "scene", magnitudes={"translation": [0], "rotation": [0], "scale": [1]})
    assert len(rows) == 6
    assert all(row["success"] and row["corner_error_px"] < 0.1 for row in rows)


def test_sample_includes_twenty_from_each_dataset_reproducibly():
    from streetchange.geometric_experiment import sample_pairs

    candidates = {name: [f"pair-{i}" for i in range(30)] for name in ("pscd", "vlcmucd")}
    sample = sample_pairs(candidates)
    assert len(sample) == 40
    assert sum(dataset == "pscd" for dataset, _ in sample) == 20
    assert sample == sample_pairs(candidates)
    assert len(sample_pairs(candidates, sample_size=2)) == 4


def test_geometric_cli_keeps_the_run_params_when_tuning_changes(tmp_path, monkeypatch, capsys):
    script = Path(__file__).resolve().parents[1] / "scripts/evaluate.py"
    prepared = tmp_path / "data" / "prepared" / "synthetic"
    image = textured_scene(320, 240)
    for pair_id in ("dev", "test"):
        folder = prepared / "pairs" / pair_id
        folder.mkdir(parents=True)
        for name, pixels in {
            "before": image, "after": image,
            "gt": np.zeros(image.shape[:2], dtype=np.uint8),
            "valid": np.full(image.shape[:2], 255, dtype=np.uint8),
        }.items():
            assert cv2.imwrite(str(folder / f"{name}.png"), pixels)
        (folder / "meta.json").write_text("{}")
    (prepared / "split.json").write_text('{"dev": "dev", "test": "test"}')
    params_path = tmp_path / "params" / "tuned.json"
    params_path.parent.mkdir()
    params_path.write_text('{"plain": {"working_long_side": 320}}')

    print_message = builtins.print

    def update_tuning_after_test_split(*args, **kwargs):
        print_message(*args, **kwargs)
        if args and str(args[0]).startswith("Geometric experiment:"):
            params_path.write_text('{"plain": {"working_long_side": 16}}')

    results = tmp_path / "results"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STREETCHANGE_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("STREETCHANGE_MODELS", str(tmp_path / "models"))
    monkeypatch.setenv("STREETCHANGE_RESULTS", str(results))
    monkeypatch.setattr(sys, "argv", [str(script), "--limit", "1", "--skip-photometric"])
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "print", update_tuning_after_test_split)
        runpy.run_path(str(script), run_name="__main__")

    assert "Geometric experiment:" in capsys.readouterr().out
    manifest = json.loads((results / "eval-partial" / "run.json").read_text())
    assert manifest["params"]["plain"]["id"] == Params(working_long_side=320).id()
    with (results / "synthetic-partial" / "geometric.csv").open(newline="") as file:
        identity = [row for row in csv.DictReader(file)
                    if row["kind"] == "translation" and float(row["magnitude"]) == 0]
    assert {row["detector"]: row["success"] for row in identity} == {"sift": "True", "orb": "True"}
