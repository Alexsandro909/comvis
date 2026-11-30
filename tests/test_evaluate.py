import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from streetchange import Params


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate.py"


def test_evaluation_writes_test_split_scores_and_params(tmp_path):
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
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / "tuned.json").write_text(
        json.dumps({"baseline": tuned}), encoding="utf-8"
    )
    results = tmp_path / "results"

    def run(*args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--skip-geometric", *args],
            cwd=tmp_path,
            env={**os.environ, "STREETCHANGE_DATA": str(data), "STREETCHANGE_RESULTS": str(results)},
            capture_output=True,
            text=True,
            check=True,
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
    assert manifest["params"]["plain"]["id"] == Params().id()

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

    run("--limit", "1", "--out", "custom-results")
    assert (tmp_path / "custom-results" / "summary.csv").is_file()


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
    subprocess.run([sys.executable, str(SCRIPT), "--limit", "1"], cwd=tmp_path,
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
    assert provenance["created"]

    subprocess.run([sys.executable, str(SCRIPT), "--limit", "1", "--skip-geometric"], cwd=tmp_path,
                   env={**os.environ, "STREETCHANGE_DATA": str(tmp_path / "data"),
                        "STREETCHANGE_RESULTS": str(results)}, check=True, capture_output=True)
    assert not (results / "synthetic-partial" / "geometric.csv").exists()
    assert not (results / "synthetic-partial" / "geometric.json").exists()


def test_partial_run_rejects_full_results_root_as_output(tmp_path):
    results = tmp_path / "results"
    result = subprocess.run([sys.executable, str(SCRIPT), "--limit", "1", "--out", str(results)],
                            cwd=tmp_path, env={**os.environ, "STREETCHANGE_RESULTS": str(results)},
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "partial" in result.stderr.lower() and "output" in result.stderr.lower()
