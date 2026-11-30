import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from streetchange import Params


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"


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
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / "tuned.json").write_text(
        json.dumps({"baseline": tuned, "plain": registered, "robust": registered}), encoding="utf-8"
    )
    results = tmp_path / "results"

    def run(*args, check=True):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            cwd=tmp_path,
            env={**os.environ, "STREETCHANGE_DATA": str(data), "STREETCHANGE_RESULTS": str(results)},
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
    assert len(curves) == 2 * 3 * 5 * 3
    assert {(r["variant"], r["detector"]) for r in curves} == {
        ("baseline", "none"), ("plain", "sift"), ("robust", "sift"),
    }
    assert {float(r["strength"]) for r in curves} == set(strengths)
    assert {r["kind"] for r in curves} == {"brightness", "gamma", "shadow"}
    assert {float(r["f1"]) for r in curves if r["variant"] == "baseline" and float(r["strength"]) == 0} == {1}
    provenance = json.loads((results / "synthetic" / "photometric.json").read_text(encoding="utf-8"))
    assert provenance["created"] == manifest["created"]
    assert provenance["datasets"] == ["synthetic"]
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

    run("--limit", "1", "--out", "custom-results", "--photometric-orb")
    assert (tmp_path / "custom-results" / "summary.csv").is_file()
    assert (tmp_path / "custom-results" / "synthetic-partial" / "photometric.csv").is_file()
    assert read_csv("photometric.csv", photometric_columns, "synthetic") == curves

    run("--skip-photometric")
    app.run()
    assert not app.exception
    assert not app.get("vega_lite_chart")
    assert any("No saved photometric experiment" in item.value for item in app.info)
