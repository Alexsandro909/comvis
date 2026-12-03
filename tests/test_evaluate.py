import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import joblib
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from streetchange import Params
from tests.synth import paste_square, textured_scene, warp


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"


def test_photometric_uses_registration_from_the_unperturbed_pair(tmp_path, monkeypatch):
    prepared = tmp_path / "data" / "prepared" / "vlcmucd"
    directory = prepared / "pairs" / "bright-scene"
    directory.mkdir(parents=True)
    before = np.clip(textured_scene(320, 240).astype(np.int16) + 185, 195, 255).astype(np.uint8)
    transform = np.array([[1., 0., 25], [0., 1., 0.], [0., 0., 1.]])
    after = warp(paste_square(before, 140, 100, 45, (0, 0, 0)), transform)
    gt = np.zeros(before.shape[:2], dtype=np.uint8)
    gt[100:145, 140:185] = 255
    for name, image in {"before": before, "after": after, "gt": gt, "valid": np.full_like(gt, 255)}.items():
        assert cv2.imwrite(str(directory / f"{name}.png"), image)
    (directory / "meta.json").write_text("{}", encoding="utf-8")
    (prepared / "split.json").write_text('{"bright-scene": "test"}', encoding="utf-8")
    params = tmp_path / "params"
    params.mkdir()
    (params / "tuned.json").write_text(json.dumps({
        # This bright textured scene is not sky; isolate fixed Registration reuse.
        variant: {"working_long_side": 320, "diff_threshold": 80, "registration_sky_mask": False}
        for variant in ("baseline", "plain", "robust")
    }), encoding="utf-8")
    results = tmp_path / "results"
    subprocess.run([sys.executable, str(SCRIPT), "--skip-geometric"], cwd=tmp_path,
                   env={**os.environ, "STREETCHANGE_DATA": str(tmp_path / "data"),
                        "STREETCHANGE_RESULTS": str(results)}, check=True, capture_output=True)

    with (results / "synthetic" / "photometric.csv").open(newline="", encoding="utf-8") as file:
        scores = {row["detector"]: float(row["f1"]) for row in csv.DictReader(file)
                  if row["variant"] == "plain" and row["kind"] == "brightness" and float(row["strength"]) == 1}
    # Full brightening clips the background texture, leaving no features for fresh Registration.
    assert set(scores) == {"orb", "sift"}
    assert min(scores.values()) > 0.95

    monkeypatch.setenv("STREETCHANGE_RESULTS", str(results))
    page = SCRIPT.parents[1] / "app" / "pages" / "evaluate.py"
    app = AppTest.from_file(str(page), default_timeout=30).run()
    assert not app.exception
    elements = list(app)
    first_chart = next(i for i, item in enumerate(elements) if item.type == "vega_lite_chart")
    assert any(item.type == "caption" and "counts vehicles as changes" in item.value
               for item in elements[first_chart - 4:first_chart])
    assert any(item.type == "caption" and "1 test Image Pair" in item.value
               for item in elements[first_chart - 4:first_chart])
    assert any("Registration is held fixed" in caption.value for caption in app.caption)

    sidecar = results / "synthetic" / "photometric.json"
    legacy = json.loads(sidecar.read_text(encoding="utf-8"))
    legacy.pop("registration", None)
    sidecar.write_text(json.dumps(legacy), encoding="utf-8")
    app.run()
    assert not app.exception
    assert len(app.get("vega_lite_chart")) == 3
    assert not any("Registration is held fixed" in caption.value for caption in app.caption)


def test_evaluation_writes_test_split_scores_and_params(tmp_path, monkeypatch):
    data = tmp_path / "data"
    prepared = data / "prepared" / "synthetic"
    for pair_id in ("a-changed", "b-unchanged"):
        directory = prepared / "pairs" / pair_id
        directory.mkdir(parents=True)
        before = np.zeros((64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        if pair_id == "a-changed":
            mask[16:48, 16:48] = 255
        images = {
            "before": before,
            "after": cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
            "gt": mask,
            "valid": np.full_like(mask, 255),
            "instances": (mask != 0).astype(np.uint16) * 300,
        }
        for name, image in images.items():
            assert cv2.imwrite(str(directory / f"{name}.png"), image)
        (directory / "meta.json").write_text("{}", encoding="utf-8")
    (prepared / "split.json").write_text(
        '{"a-changed": "test", "b-unchanged": "test", "dev": "dev"}', encoding="utf-8"
    )

    other = data / "prepared" / "other"
    other.mkdir()
    (other / "split.json").write_text('{"not-selected": "dev"}', encoding="utf-8")
    tuned = {"working_long_side": 32, "blur_ksize": 1, "morph_ksize": 1}
    registered = {"working_long_side": 64}
    provenance = {"dataset": ["synthetic"], "split": "dev", "created": "2026-01-02"}
    (tmp_path / "params").mkdir()
    tuned_path = tmp_path / "params" / "tuned.json"
    tuned_path.write_text(json.dumps({
        "_meta": provenance, "baseline": tuned, "plain": registered, "robust": registered,
    }), encoding="utf-8")
    results = tmp_path / "results"

    models = tmp_path / "models"

    def run(*args, check=True):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--skip-geometric", *args],
            cwd=tmp_path,
            env={**os.environ, "STREETCHANGE_DATA": str(data), "STREETCHANGE_RESULTS": str(results),
                 "STREETCHANGE_MODELS": str(models)},
            capture_output=True,
            text=True,
            check=check,
        )

    def read_csv(name, columns, folder="eval"):
        with (results / folder / name).open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            assert reader.fieldnames == columns.split()
            return list(reader)

    per_pair_columns = (
        "dataset pair_id variant detector precision recall f1 iou hit_rate false_alarms "
        "runtime_s low_confidence inlier_count inlier_ratio overlap n_regions n_suppressed params_id"
    )
    summary_columns = (
        "dataset variant detector precision recall f1 iou hit_rate false_alarms_per_pair "
        "mean_runtime_s low_confidence_rate n_pairs params_id"
    )

    run()
    pairs = read_csv("per_pair.csv", per_pair_columns)
    assert {row["pair_id"] for row in pairs} == {"a-changed", "b-unchanged"}
    summaries = read_csv("summary.csv", summary_columns)
    combinations = {(row["variant"], row["detector"]) for row in summaries}
    assert {("baseline", "none"), ("plain", "sift"), ("plain", "orb")} <= combinations
    assert len(summaries) == len(combinations)
    baseline = [row for row in pairs if row["variant"] == "baseline"]
    assert [row["hit_rate"] for row in baseline] == ["1.0", ""]
    assert {row["n_suppressed"] for row in baseline} == {"0"}
    summary = next(row for row in summaries if row["variant"] == "baseline")
    assert summary["n_pairs"] == "2"
    assert float(summary["hit_rate"]) == 1
    assert float(summary["f1"]) == 1
    assert float(summary["mean_runtime_s"]) > 0

    manifest = json.loads((results / "eval" / "run.json").read_text(encoding="utf-8"))
    tuned_id = Params.from_dict(tuned).id()
    assert manifest["vehicle_model"] == {"loaded": False, "sha256": None}
    models.mkdir()
    model = models / "vehicle_hog_svm.joblib"
    descriptor = cv2.HOGDescriptor((80, 64), (16, 16), (8, 8), (8, 8), 9)
    joblib.dump({"svm": np.zeros(descriptor.getDescriptorSize() + 1, dtype=np.float32),
                 "threshold": 1.0}, model)
    run("--limit", "1", "--skip-photometric", "--out", str(tmp_path / "model-results"))
    partial = json.loads((tmp_path / "model-results" / "eval-partial" / "run.json").read_text(encoding="utf-8"))
    assert partial["vehicle_model"] == {"loaded": True, "sha256": sha256(model.read_bytes()).hexdigest()}
    assert manifest["split"] == "test"
    assert manifest["limit"] is None
    assert manifest["dataset_filter"] is None
    assert manifest["datasets"] == ["synthetic"]
    assert manifest["params"]["baseline"]["id"] == summary["params_id"] == tuned_id
    assert {row["params_id"] for row in baseline} == {tuned_id}
    assert manifest["params"]["plain"]["id"] == Params.from_dict(registered).id()

    photometric_columns = "dataset variant detector kind strength pair_id precision recall f1 iou"
    curves = read_csv("photometric.csv", photometric_columns, "synthetic")
    strengths = [0, 0.25, 0.5, 0.75, 1]
    assert len(curves) == 2 * 3 * 5 * 5
    assert {(r["variant"], r["detector"]) for r in curves} == {
        ("baseline", "none"), ("plain", "sift"), ("robust", "sift"),
        ("plain", "orb"), ("robust", "orb"),
    }
    assert {float(r["strength"]) for r in curves} == set(strengths)
    assert {r["kind"] for r in curves} == {"brightness", "gamma", "shadow"}
    assert {float(r["f1"]) for r in curves if r["variant"] == "baseline" and float(r["strength"]) == 0} == {1}
    provenance = json.loads((results / "synthetic" / "photometric.json").read_text(encoding="utf-8"))
    assert provenance["created"] == manifest["created"]
    assert provenance["datasets"] == {"synthetic": 2}
    assert provenance["split"] == "test"
    assert provenance["n_pairs"] == 2
    assert provenance["strengths"] == strengths

    monkeypatch.setenv("STREETCHANGE_RESULTS", str(results))
    page = SCRIPT.parents[1] / "app" / "pages" / "evaluate.py"
    app = AppTest.from_file(str(page), default_timeout=30).run()
    assert not app.exception
    assert len(app.get("vega_lite_chart")) == 3
    rejected = run("--photometric-sample", "0", check=False)
    assert rejected.returncode == 2
    assert read_csv("photometric.csv", photometric_columns, "synthetic") == curves

    blocked = tmp_path / "blocked-results"
    previous = {path.name: path.read_bytes() for path in (results / "synthetic").iterdir()}
    (blocked / "synthetic").mkdir(parents=True)
    for name, contents in previous.items():
        (blocked / "synthetic" / name).write_bytes(contents)
    (blocked / "eval").write_text("This file prevents staging the evaluation.", encoding="utf-8")
    assert run("--out", str(blocked), check=False).returncode != 0
    assert {path.name: path.read_bytes() for path in (blocked / "synthetic").iterdir()} == previous

    snapshot = {path.name: path.read_bytes() for path in (results / "eval").iterdir()}
    for args, limit, dataset_filter, pair_ids in [
        (("--limit", "1"), 1, None, {"a-changed"}),
        (("--dataset", "synthetic"), None, "synthetic", {"a-changed", "b-unchanged"}),
    ]:
        assert f"{len(pair_ids)}/{len(pair_ids)}" in run(*args).stdout
        partial = read_csv("per_pair.csv", per_pair_columns, "eval-partial")
        assert {row["pair_id"] for row in partial} == pair_ids
        partial_manifest = json.loads(
            (results / "eval-partial" / "run.json").read_text(encoding="utf-8")
        )
        assert partial_manifest["limit"] == limit
        assert partial_manifest["dataset_filter"] == dataset_filter
        assert {path.name: path.read_bytes() for path in (results / "eval").iterdir()} == snapshot

    run("--limit", "1", "--out", "custom-results", "--skip-photometric-orb")
    assert (tmp_path / "custom-results" / "eval-partial" / "summary.csv").is_file()
    custom = read_csv("photometric.csv", photometric_columns, tmp_path / "custom-results" / "synthetic-partial")
    assert len(custom) == 3 * 5 * 3
    assert {r["detector"] for r in custom} == {"none", "sift"}
    assert read_csv("photometric.csv", photometric_columns, "synthetic") == curves

    run("--skip-photometric")
    app.run()
    assert not app.exception
    assert not app.get("vega_lite_chart")
    assert any("No saved photometric experiment" in item.value for item in app.info)

    tuned_path.unlink()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STREETCHANGE_RESULTS", str(results))
    page = SCRIPT.parents[1] / "app" / "pages" / "evaluate.py"
    app = AppTest.from_file(str(page)).run(timeout=15)
    assert not app.exception
    captions = {caption.value for caption in app.caption}
    assert "Baseline: tuned on synthetic (dev split), created 2026-01-02." in captions
    assert {f"{variant}: tuned on synthetic (dev split), created 2026-01-02."
            for variant in ("Plain", "Robust")} <= captions
    assert tuned_id in app.dataframe[0].value["Params ID"].values


def test_partial_run_saves_geometric_results_from_dev(tmp_path):
    data = tmp_path / "data" / "prepared" / "synthetic"
    for pair_id in ("dev", "test"):
        directory = data / "pairs" / pair_id
        directory.mkdir(parents=True)
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        for name in ("before", "after", "gt", "valid"):
            assert cv2.imwrite(str(directory / f"{name}.png"), image)
        (directory / "meta.json").write_text("{}", encoding="utf-8")
    (data / "split.json").write_text('{"dev":"dev", "test":"test"}', encoding="utf-8")
    results = tmp_path / "results"
    subprocess.run([sys.executable, str(SCRIPT), "--limit", "1", "--skip-photometric"], cwd=tmp_path,
                   env={**os.environ, "STREETCHANGE_DATA": str(tmp_path / "data"),
                        "STREETCHANGE_RESULTS": str(results)}, check=True, capture_output=True)
    with (results / "synthetic-partial" / "geometric.csv").open(newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == "detector kind magnitude pair_id corner_error_px success runtime_s".split()
        rows = list(reader)
    assert {row["pair_id"] for row in rows} == {"synthetic/dev"}
    assert {row["detector"] for row in rows} == {"sift", "orb"}
    assert {row["kind"] for row in rows} == {"translation", "rotation", "scale"}
    assert not (results / "synthetic" / "geometric.csv").exists()
    provenance = json.loads((results / "synthetic-partial" / "geometric.json").read_text())
    assert provenance["datasets"] == {"synthetic": 1}
    assert provenance["split"] == "dev"
    assert provenance["n_pairs"] == 1
    assert all(len(values) >= 4 for values in provenance["magnitudes"].values())
    manifest = json.loads((results / "eval-partial" / "run.json").read_text())
    assert provenance["created"] == manifest["created"]

    subprocess.run([sys.executable, str(SCRIPT), "--limit", "1", "--skip-geometric", "--skip-photometric"], cwd=tmp_path,
                   env={**os.environ, "STREETCHANGE_DATA": str(tmp_path / "data"),
                        "STREETCHANGE_RESULTS": str(results)}, check=True, capture_output=True)
    assert not (results / "synthetic-partial" / "geometric.csv").exists()
    assert not (results / "synthetic-partial" / "geometric.json").exists()


def test_rejected_rerun_preserves_geometric_results(tmp_path):
    results = tmp_path / "results"
    synthetic = results / "synthetic"
    synthetic.mkdir(parents=True)
    previous = {"geometric.csv": b"previous results", "geometric.json": b"{}"}
    for name, content in previous.items():
        (synthetic / name).write_bytes(content)
    result = subprocess.run([sys.executable, str(SCRIPT), "--skip-geometric"],
                            cwd=tmp_path, env={**os.environ, "STREETCHANGE_RESULTS": str(results),
                                               "STREETCHANGE_DATA": str(tmp_path / "empty")},
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "No test Image Pairs" in result.stderr
    assert {path.name: path.read_bytes() for path in synthetic.iterdir()} == previous


@pytest.mark.parametrize("output", ["custom", "results"])
def test_cli_default_samples_twenty_per_dataset_and_keeps_full_output(tmp_path, output):
    data = tmp_path / "data"
    out = tmp_path / output
    params = tmp_path / "params"
    params.mkdir()
    (params / "tuned.json").write_text(json.dumps({
        variant: {"working_long_side": 64} for variant in ("baseline", "plain", "robust")
    }))
    for dataset in ("first", "second"):
        prepared = data / "prepared" / dataset
        splits = {"test": "test", **{f"dev-{i}": "dev" for i in range(21)}}
        for pair_id in splits:
            directory = prepared / "pairs" / pair_id
            directory.mkdir(parents=True)
            image = np.zeros((64, 64, 3), dtype=np.uint8)
            for name in ("before", "after", "gt", "valid"):
                assert cv2.imwrite(str(directory / f"{name}.png"), image)
            (directory / "meta.json").write_text("{}", encoding="utf-8")
        (prepared / "split.json").write_text(json.dumps(splits), encoding="utf-8")

    def run(*args):
        subprocess.run([sys.executable, str(SCRIPT), "--out", str(out), "--skip-photometric", *args], cwd=tmp_path,
                       env={**os.environ, "STREETCHANGE_DATA": str(data),
                            "STREETCHANGE_RESULTS": str(tmp_path / "results")},
                       check=True, capture_output=True)

    run()
    csv_path = out / "synthetic" / "geometric.csv"
    with csv_path.open(newline="", encoding="utf-8") as file:
        pair_ids = {row["pair_id"] for row in csv.DictReader(file)}
    assert {dataset: sum(p.startswith(dataset + "/") for p in pair_ids)
            for dataset in ("first", "second")} == {"first": 20, "second": 20}
    manifest = out / "eval" / "run.json"
    full_csv = csv_path.read_bytes()
    run("--limit", "1")
    assert csv_path.read_bytes() == full_csv
    assert (out / "synthetic-partial" / "geometric.csv").is_file()
    assert json.loads(manifest.read_text())["limit"] is None
    assert json.loads((out / "eval-partial" / "run.json").read_text())["limit"] == 1


def test_evaluation_saves_lowest_f1_gallery_and_keeps_full_run(tmp_path):
    prepared = tmp_path / "data" / "prepared" / "synthetic"
    splits = {"a-perfect": "test", "z-missed": "test", "dev": "dev"}
    for pair_id in splits:
        directory = prepared / "pairs" / pair_id
        directory.mkdir(parents=True)
        before = np.zeros((64, 2048, 3), dtype=np.uint8)
        gt = np.zeros(before.shape[:2], dtype=np.uint8)
        if pair_id != "a-perfect":
            gt[:, 512:1024] = 255
        for name, image in {"before": before, "after": before, "gt": gt,
                            "valid": np.full_like(gt, 255)}.items():
            assert cv2.imwrite(str(directory / f"{name}.png"), image)
        (directory / "meta.json").write_text("{}", encoding="utf-8")
    (prepared / "split.json").write_text(json.dumps(splits), encoding="utf-8")
    results = tmp_path / "results"

    def run(*args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--skip-geometric", "--skip-photometric", *args], cwd=tmp_path,
            env={**os.environ, "STREETCHANGE_DATA": str(tmp_path / "data"),
                 "STREETCHANGE_RESULTS": str(results)}, capture_output=True, text=True,
        )

    full = run("--worst-count", "1")
    assert full.returncode == 0, full.stderr
    worst = results / "worst"
    baseline = worst / "synthetic" / "baseline-none"
    assert [path.name for path in baseline.iterdir()] == ["1_z-missed"]
    example = baseline / "1_z-missed"
    info = json.loads((example / "info.json").read_text(encoding="utf-8"))
    manifest = json.loads((results / "eval" / "run.json").read_text(encoding="utf-8"))
    assert info["f1"] == 0
    assert info["created"] == manifest["created"]
    for name in ("before", "after", "gt", "prediction", "suppressed"):
        assert cv2.imread(str(example / f"{name}.png")).shape == (32, 1024, 3)
    assert (cv2.imread(str(example / "gt.png")) != 0).any()

    snapshot = {path: path.read_bytes() for path in worst.rglob("*") if path.is_file()}
    partial = run("--limit", "1")
    assert partial.returncode == 0, partial.stderr
    assert (results / "worst-partial" / "synthetic" / "baseline-none" / "1_a-perfect").is_dir()
    assert run("--worst-count", "-1").returncode != 0
    assert {path: path.read_bytes() for path in worst.rglob("*") if path.is_file()} == snapshot
