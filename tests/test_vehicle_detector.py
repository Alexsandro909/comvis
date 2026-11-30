from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

from streetchange import TransientKind, default_transient_detector


def test_train_vehicle_detector_round_trip(tmp_path):
    data = tmp_path / "data"
    prepared = data / "prepared" / "pscd"
    raw = data / "raw" / "PSCD"
    models = tmp_path / "models"
    results = tmp_path / "results"
    split = {"00000_000": "train", "00003_000": "train", "00040_000": "train", "00055_000": "train",
             "00065_000": "train", "00001_000": "dev", "00002_000": "test"}
    crops = prepared / "vehicles" / "train"
    crops.mkdir(parents=True)
    (prepared / "split.json").write_text(json.dumps(split))
    pattern = np.full((64, 80, 3), 45, np.uint8)
    cv2.rectangle(pattern, (2, 14), (77, 50), (225, 225, 225), -1)
    cv2.rectangle(pattern, (17, 3), (61, 29), (225, 225, 225), -1)
    for x in (18, 62):
        cv2.circle(pattern, (x, 49), 10, (20, 20, 20), -1)
    for index in range(3):
        cv2.imwrite(str(crops / f"00000_000_before_{index + 1}.png"), pattern + index)
    # A stale crop export must not bypass the current split assignment.
    for index in (1, 2, 40, 55, 65):
        (crops / f"{index:05}_000_before_1.png").write_bytes(b"not a training crop")
    classes = [{"name": "ignore"}, {"name": "moving-object--vehicle"}]
    raw.mkdir(parents=True)
    (raw / "labels_vista2PSCD_66to11.json").write_text(json.dumps({"labels_vista2PSCD": classes}))

    target = np.full((128, 160, 3), 45, np.uint8)
    target[32:96, 40:120] = pattern
    for index in (0, 1, 3, 65):
        pair = prepared / "pairs" / f"{index:05}_000"
        pair.mkdir(parents=True)
        (pair / "meta.json").write_text(json.dumps({"panorama_id": f"{index:05}", "heading_deg": 0}))
        for image_name, time in (("before", "t0"), ("after", "t1")):
            view = target if index == 65 and time == "t0" else np.full_like(target, 45)
            cv2.imwrite(str(pair / f"{image_name}.png"), view)
            # A centered instance covers ~80x64 pixels under the 90-degree projection.
            labels = np.zeros((256, 512), np.uint8)
            if index == 3 and time == "t1":
                # Both photos must be excluded from negative sampling here.
                labels.fill(1)
            elif index in (1, 65) and time == "t0":
                labels[97:159, 218:294] = 1
            for layer in ("label", "label_instance"):
                folder = raw / f"{layer}_{time}"
                folder.mkdir(exist_ok=True)
                Image.fromarray(labels).save(folder / f"{index:05}.png")

    assert not any(box.kind == TransientKind.VEHICLE for box in default_transient_detector(models).detect(target))
    env = {
        **os.environ, "STREETCHANGE_DATA": str(data),
        "STREETCHANGE_MODELS": str(models), "STREETCHANGE_RESULTS": str(results),
    }
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_vehicle_detector.py"
    subprocess.run([sys.executable, str(script), "--raw-root", str(raw)], env=env, check=True)

    model_path = models / "vehicle_hog_svm.joblib"
    assert model_path.is_file()
    boxes = [box.bbox for box in default_transient_detector(models).detect(target)
             if box.kind == TransientKind.VEHICLE]
    assert any(abs(x - 40) <= 8 and abs(y - 32) <= 8 and (w, h) == (80, 64)
               for x, y, w, h in boxes)
    report = json.loads((results / "detector" / "vehicle.json").read_text())
    assert report["model_sha256"] == sha256(model_path.read_bytes()).hexdigest()
    assert report["split"] == "dev"
    assert report["calibration"]["location_blocks"] == [6]
    assert report["calibration"]["threshold"] == report["threshold"]
    assert report["n_views"] == 1
    assert report["n_photos"] == 2
    assert "changed-vehicle annotations" in report["scope"]
    assert report["n_positive"] == 1
    assert report["recall"] == 0.0
    assert report["n_train_positive"] == 6
    assert report["n_train_random_negative"] == 8


def test_evaluate_shows_saved_vehicle_precision_and_recall(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("STREETCHANGE_RESULTS", str(tmp_path))
    report = tmp_path / "detector" / "vehicle.json"
    report.parent.mkdir()
    report.write_text(json.dumps({
        "split": "dev", "precision": 0.625, "recall": 0.375,
        "n_positive": 80, "n_negative": 120,
    }), encoding="utf-8")

    page_path = Path(__file__).resolve().parents[1] / "app/pages/evaluate.py"
    page = AppTest.from_file(str(page_path), default_timeout=30).run()

    assert not page.exception
    assert {metric.label: metric.value for metric in page.metric} == {
        "Vehicle precision": "62.50%", "Vehicle recall": "37.50%",
    }


def test_inspect_explains_missing_vehicle_model(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("STREETCHANGE_MODELS", str(tmp_path))
    page_path = Path(__file__).resolve().parents[1] / "app/pages/inspect.py"
    page = AppTest.from_file(str(page_path), default_timeout=30).run()
    _, encoded = cv2.imencode(".png", np.zeros((160, 160, 3), np.uint8))
    for key in ("before_photo", "after_photo"):
        page.file_uploader(key=key).upload(f"{key}.png", encoded.tobytes(), "image/png")
    page.run()

    assert not page.exception
    assert any("Vehicle suppression is off" in item.value and
               "uv run python scripts/train_vehicle_detector.py" in item.value for item in page.info)
