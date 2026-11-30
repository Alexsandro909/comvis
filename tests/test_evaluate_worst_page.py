import json
from pathlib import Path

import cv2
import numpy as np

from streamlit.testing.v1 import AppTest


def test_evaluate_browses_saved_worst_image_pairs_for_selected_run(tmp_path, monkeypatch):
    results = tmp_path / "results"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STREETCHANGE_RESULTS", str(results))
    page = Path(__file__).resolve().parents[1] / "app" / "pages" / "evaluate.py"
    app = AppTest.from_file(str(page)).run()
    assert any("No saved worst-case Image Pairs" in item.value for item in app.info)

    evaluation = results / "eval-partial"
    evaluation.mkdir(parents=True)
    (evaluation / "run.json").write_text('{"created": "current", "limit": 2}')
    (evaluation / "summary.csv").write_text(
        "dataset,variant,detector,precision,recall,f1,iou,hit_rate,false_alarms_per_pair,"
        "mean_runtime_s,low_confidence_rate,n_pairs,params_id\n"
        "pscd,robust,orb,0.5,0.5,0.5,0.33,0.5,0,0.2,0,2,abcd\n"
    )
    worst = results / "worst-partial" / "pscd" / "robust-orb"
    for rank, pair_id, created in [(1, "miss", "current"), (2, "extra", "current"), (3, "old", "previous")]:
        folder = worst / f"{rank}_{pair_id}"
        folder.mkdir(parents=True)
        for name in ("before", "after", "gt", "prediction", "suppressed"):
            assert cv2.imwrite(str(folder / f"{name}.png"), np.zeros((16, 16, 3), dtype=np.uint8))
        (folder / "info.json").write_text(json.dumps({
            "rank": rank, "pair_id": pair_id, "created": created, "precision": 0.5,
            "recall": 0.25, "f1": 0.333, "iou": 0.2, "n_suppressed": 1,
            "suppressed_reasons": ["vehicle"],
        }))

    app.run()
    assert not app.exception
    widgets = {item.label: item for item in app.selectbox}
    assert widgets["Worst-case dataset"].options == ["PSCD"]
    assert widgets["Pipeline Variant and feature detector"].options == ["Robust / ORB"]
    ranking = widgets["Worst-case rank"]
    assert ranking.options == ["1. miss", "2. extra"]
    ranking.select_index(1).run()
    assert not app.exception
    assert any(item.label == "F1" and item.value == "0.333" for item in app.metric)
    assert [image.proto.imgs[0].caption for image in app.get("image")] == [
        "Before", "After", "Ground truth", "Prediction", "Suppressed Regions",
    ]
    assert any("Suppressed Regions" in item.value and "vehicle" in item.value for item in app.caption)


def test_evaluate_shows_dev_vehicle_reliability_beside_robust_test_suppression(tmp_path, monkeypatch):
    results = tmp_path / "results"
    monkeypatch.setenv("STREETCHANGE_RESULTS", str(results))
    models = tmp_path / "models"
    monkeypatch.setenv("STREETCHANGE_MODELS", str(models))
    page = Path(__file__).resolve().parents[1] / "app" / "pages" / "evaluate.py"
    app = AppTest.from_file(str(page)).run()
    assert any("No vehicle detector trained yet" in item.value for item in app.info)

    models.mkdir()
    (models / "vehicle_hog_svm.joblib").touch()
    app.run()
    assert not app.exception
    assert any(
        item.value == "No vehicle detector scores saved yet. "
        "Run `uv run python scripts/train_vehicle_detector.py` to save dev scores."
        for item in app.info
    )
    assert all("No vehicle detector trained yet" not in item.value for item in app.info)

    detector = results / "detector"
    detector.mkdir(parents=True)
    scope = "Matched against changed-vehicle annotations. Measured precision is a lower bound."
    (detector / "vehicle.json").write_text(json.dumps({
        "split": "dev", "precision": 0.0223398, "recall": 0.01187129, "n_positive": 6402,
        "n_negative": 144, "n_views": 600, "n_photos": 1200, "iou_threshold": 0.5, "scope": scope,
    }))
    evaluation = results / "eval"
    evaluation.mkdir()
    (evaluation / "run.json").write_text('{"created": "current"}')
    (evaluation / "summary.csv").write_text(
        "dataset,variant,detector,precision,recall,f1,iou,hit_rate,false_alarms_per_pair,"
        "mean_runtime_s,low_confidence_rate,n_pairs,params_id\n"
        "pscd,robust,sift,0.5,0.5,0.5,0.33,0.5,0,0.2,0,2,abcd\n"
    )
    (evaluation / "per_pair.csv").write_text(
        "dataset,variant,detector,n_suppressed\n"
        "pscd,robust,sift,0\npscd,robust,sift,3\npscd,plain,sift,0\n"
    )
    app.run()
    assert not app.exception
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Vehicle precision"] == "2.23%"
    assert metrics["Vehicle recall"] == "1.19%"
    assert any("PSCD dev split" in item.value and "600 Image Pairs" in item.value
               and "IoU ≥ 0.5" in item.value for item in app.caption)
    assert scope in [item.value for item in app.caption]
    table = app.dataframe[-1].value
    assert table["Mean Suppressed Regions per Image Pair"].tolist() == [1.5]
    assert table["Feature detector"].tolist() == ["SIFT"]
