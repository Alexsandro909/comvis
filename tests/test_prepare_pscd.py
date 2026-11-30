import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from streetchange.datasets import available_datasets, list_pairs, load_pair


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_pscd.py"


def write(root, folder, image, index=0):
    directory = root / folder
    directory.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(directory / f"{index:08}.png"), image)


def write_classes(raw, *names):
    classes = [{"name": name} for name in names]
    (raw / "labels_vista2PSCD_66to11.json").write_text(json.dumps({"labels_vista2PSCD": classes}))


def write_empty_sensor(raw, shape):
    assert cv2.imwrite(str(raw / "sensor_mask.png"), np.zeros(shape, np.uint8))


def prepare(data, *options):
    subprocess.run(
        [sys.executable, str(SCRIPT), *options],
        env={**os.environ, "STREETCHANGE_DATA": str(data)},
        check=True,
    )
    return data / "prepared" / "pscd"


@pytest.mark.parametrize("cropped", (False, True), ids=("full-sphere", "released-crop"))
def test_prepares_eight_rectilinear_views_with_aligned_masks(tmp_path, cropped):
    raw = tmp_path / "raw" / "PSCD" / "incomplete" / "complete"
    height, width = (2048, 4096) if cropped else (180, 360)
    rows = np.arange(384, 1536) if cropped else np.arange(height)
    latitude = (90 - (rows + 0.5) * 180 / height)[:, None]
    longitude = ((np.arange(width) + 0.5) * 360 / width - 180)[None, :]
    # A ray crossing the horizontal plane y/z = tan(15°) appears on a
    # straight horizontal line in a pinhole View pointing at longitude zero.
    above_plane = np.tan(np.deg2rad(latitude)) > np.cos(np.deg2rad(longitude)) * np.tan(np.deg2rad(15))
    mask = above_plane.astype(np.uint8) * 255
    for folder in ("t0", "t1"):
        write(raw, folder, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
        write(raw, f"label_{folder}", np.zeros_like(mask))
    write(raw, "mask", mask)
    write_classes(raw, "ignore")
    write_empty_sensor(raw, mask.shape)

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


def test_missing_semantics_fail_before_publishing(tmp_path):
    raw = tmp_path / "raw" / "PSCD"
    image = np.zeros((90, 180), np.uint8)
    for folder in ("t0", "t1", "mask"):
        write(raw, folder, image)
    write_classes(raw, "ignore")
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        env={**os.environ, "STREETCHANGE_DATA": str(tmp_path)},
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "Missing PSCD semantic labels" in result.stderr
    assert not (tmp_path / "prepared" / "pscd").exists()

def test_adapts_ground_truth_and_preserves_vehicle_pixels_for_scoring(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "PSCD"
    image = np.full((90, 180, 3), 123, np.uint8)
    labels = np.zeros(image.shape[:2], np.uint8)
    mask = np.zeros_like(labels)
    mask[40:50, 62:118] = 255
    labels[40:50, 78:86] = 1
    labels[40:50, 94:102] = 8
    privacy = np.zeros_like(labels)
    privacy[40:50, 88:92] = 255
    for folder in ("t0", "t1"):
        write(raw, folder, image)
    write(raw, "mask", mask)
    write(raw, "label_t0", np.where(labels == 1, labels, 0).astype(np.uint8))
    write(raw, "label_t1", np.where(labels == 8, labels, 0).astype(np.uint8))
    write(raw, "privacy_mask_t1", privacy)
    write_empty_sensor(raw, mask.shape)
    classes = [{"name": name} for name in (
        "ignore", "moving-object--vehicle", "moving-object--vehicle-group", "barrier",
        "structure", "lane-marking", "object-traffic", "object-others", "human"
    )]
    (raw / "labels_vista2PSCD_66to11.json").write_text(json.dumps({"labels_vista2PSCD": classes}))

    prepare(tmp_path)
    monkeypatch.setenv("STREETCHANGE_DATA", str(tmp_path))
    assert "pscd" in available_datasets()
    assert "00000000_000" in list_pairs("pscd", "train")
    view = load_pair("pscd", "00000000_000")
    assert view.gt.dtype == view.valid.dtype == np.bool_
    assert "sky is scored" in view.meta["valid_note"]
    # In the middle row x=400 and x=625 see the vehicle and person.
    assert view.gt[384, [260, 400, 512, 625, 765]].tolist() == [True, False, True, False, True]
    assert view.valid[384, [260, 400, 512, 625, 765]].tolist() == [True, True, False, True, True]

def test_location_split_and_vehicle_instance_crops(tmp_path):
    raw = tmp_path / "raw" / "PSCD"
    image = np.full((90, 180, 3), 123, np.uint8)
    labels = np.zeros(image.shape[:2], np.uint8)
    labels[42:48, 87:93] = 1
    labels[42:48, 96:101] = 2
    instances = np.zeros(labels.shape, np.uint16)
    instances[labels == 1] = 300
    instances[labels == 2] = 500
    labels[42:48, 75:80] = 3
    instances[labels == 3] = 800
    labels[45, 84] = 1
    instances[45, 84] = 301
    labels[41:43, 104:115] = 1
    instances[41:43, 104:115] = 302
    classes = [{"name": name} for name in (
        "ignore", "moving-object--vehicle", "human", "structure"
    )]
    raw.mkdir(parents=True)
    (raw / "labels_vista2PSCD_66to11.json").write_text(json.dumps({"labels_vista2PSCD": classes}))
    for index in (0, 1, 10, 20, 30, 40):
        for folder in ("t0", "t1"):
            write(raw, folder, image, index)
            write(raw, f"label_{folder}", labels, index)
            write(raw, f"label_instance_{folder}", instances, index)
        write(raw, "mask", (labels != 0).astype(np.uint8) * 255, index)
    write_empty_sensor(raw, labels.shape)

    prepared = prepare(tmp_path, "--split-buffer", "0")
    split = json.loads((prepared / "split.json").read_text())
    locations = {}
    panoramas = {}
    for pair_id, partition in split.items():
        assert partition in {"train", "dev", "test"}
        directory = prepared / "pairs" / pair_id
        meta = json.loads((directory / "meta.json").read_text())
        locations.setdefault(meta["location"], set()).add(partition)
        panoramas.setdefault(meta["panorama_id"], []).append(meta["location"])
    assert len(locations) == 5
    assert all(len(partitions) == 1 for partitions in locations.values())
    assert all(len(loc) == 8 and len(set(loc)) == 1 for loc in panoramas.values())
    assert panoramas["00000000"] == panoramas["00000001"]
    assert sorted(part for part, in locations.values()) == ["dev", "test", "train", "train", "train"]

    instance_map = cv2.imread(str(prepared / "pairs" / "00000000_000" / "instances.png"), -1)
    assert instance_map.dtype == np.uint16
    assert instance_map[384, 300] > 0
    assert instance_map[384, 512] == 0

    crops = list((prepared / "vehicles" / "train").glob("*.png"))
    assert len(crops) == 8
    for crop in crops:
        pair_id, time, instance_id = crop.stem.rsplit("_", 2)
        assert split[pair_id] == "train"
        assert time in {"before", "after"}
        assert instance_id == "300"
        pixels = cv2.imread(str(crop))
        assert 100 < pixels.shape[0] < 115
        assert 100 < pixels.shape[1] < 115


def test_split_boundaries_leave_panorama_buffers(tmp_path):
    raw = tmp_path / "raw" / "PSCD"
    image = np.zeros((90, 180), np.uint8)
    indices = [*range(0, 150, 10), 89, 99, 119, 129]
    for index in indices:
        for folder in ("t0", "t1", "mask", "label_t0", "label_t1"):
            write(raw, folder, image, index)
    write_classes(raw, "ignore")

    prepared = prepare(tmp_path)
    manifest = json.loads((prepared / "split.json").read_text())
    assignments = {int(pair.split("_")[0]): split for pair, split in manifest.items()}
    assert set(assignments.values()) == {"train", "dev", "test"}
    dropped = json.loads((prepared / "split_buffer.json").read_text())
    assert dropped["panoramas_each_side"] == 10
    assert dropped["dropped_indices"] == [
        index for index in sorted(indices)
        if any(boundary - 10 <= index < boundary + 10 for boundary in dropped["boundary_indices"])
    ]
    assert set(assignments) == set(indices) - set(dropped["dropped_indices"])
    assert all(abs(a - b) > 20 for a in assignments for b in assignments if assignments[a] != assignments[b])


def test_estimates_sensor_footprint_from_train_panoramas_only(tmp_path):
    raw = tmp_path / "raw" / "PSCD"
    shape = (90, 180)
    footprint = np.zeros(shape, bool)
    footprint[55:, 86:94] = True
    for index in (0, 1, 10, 20):
        for time, value in (("t0", 25), ("t1", 225 if index else 25)):
            image = np.full((*shape, 3), value, np.uint8)
            if index >= 10:
                image[footprint] = 0
            else:
                image[footprint] = 190 if index == 1 and time == "t1" else 100
            image[36:40, 86:94] = 100  # Stable area disconnected from the bottom.
            write(raw, time, image, index)
            write(raw, f"label_{time}", np.ones(shape, np.uint8), index)
        write(raw, "mask", np.full(shape, 255, np.uint8), index)
    write_classes(raw, "ignore", "structure")

    prepared = prepare(tmp_path, "--split-buffer", "0")
    split = json.loads((prepared / "split.json").read_text())
    assert [split[f"{index:08}_000"] for index in (0, 1, 10, 20)] == ["train", "train", "dev", "test"]
    sensor = cv2.imread(str(prepared / "sensor_mask.png"), cv2.IMREAD_GRAYSCALE)
    expected = cv2.dilate(footprint.astype(np.uint8), np.ones((17, 17), np.uint8))
    np.testing.assert_array_equal(sensor, expected * 255)
    assert (prepared / "sensor_composite.png").is_file()
    view = prepared / "pairs" / "00000000_000"
    valid = cv2.imread(str(view / "valid.png"), cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(str(view / "gt.png"), cv2.IMREAD_GRAYSCALE)
    assert valid[650, 512] == 0
    assert valid[240, 512] == 255
    assert gt[650, 512] == 255


def test_published_sensor_mask_takes_precedence_and_resizes_as_binary(tmp_path):
    base = tmp_path / "raw" / "PSCD"
    raw = base / "nested"
    shape = (90, 180)
    for folder in ("t0", "t1", "mask", "label_t0", "label_t1"):
        write(raw, folder, np.zeros(shape, np.uint8))
    write_classes(raw, "ignore")
    write_empty_sensor(raw, shape)
    published = np.full((45, 90), 12, np.uint8)
    published[27:, 43:47] = 240
    assert cv2.imwrite(str(base / "sensor_mask.jpeg"), published)
    prepared = prepare(tmp_path)
    actual = cv2.imread(str(prepared / "sensor_mask.png"), cv2.IMREAD_GRAYSCALE)
    expected = cv2.resize((published >= 128).astype(np.uint8) * 255, (180, 90),
                          interpolation=cv2.INTER_NEAREST)
    np.testing.assert_array_equal(actual, expected)
    assert (prepared / "sensor_composite.png").is_file()


def test_explicit_sky_and_void_in_either_time_are_excluded_from_valid_only(tmp_path):
    raw = tmp_path / "raw" / "PSCD"
    shape = (90, 180)
    before = np.zeros(shape, np.uint8)
    after = before.copy()
    before[42:48, 78:86] = 1
    after[42:48, 94:102] = 2
    for time, labels in (("t0", before), ("t1", after)):
        write(raw, time, np.zeros(shape, np.uint8))
        write(raw, f"label_{time}", labels)
    write(raw, "mask", np.full(shape, 255, np.uint8))
    write_classes(raw, "structure", "nature--sky", "void--unlabeled")
    write_empty_sensor(raw, shape)

    view = prepare(tmp_path) / "pairs" / "00000000_000"
    valid = cv2.imread(str(view / "valid.png"), cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(str(view / "gt.png"), cv2.IMREAD_GRAYSCALE)
    assert valid[384, [260, 400, 512, 625, 765]].tolist() == [255, 0, 255, 0, 255]
    assert gt[384, [260, 400, 512, 625, 765]].tolist() == [255] * 5


def test_split_balances_retained_panorama_pairs_after_revisits(tmp_path):
    raw = tmp_path / "raw" / "PSCD"
    random = np.random.default_rng(28)
    shape = (180, 360)
    empty = np.zeros(shape, np.uint8)
    revisit = random.integers(0, 256, shape, dtype=np.uint8)
    for index in range(0, 160, 10):
        image = revisit if index in (0, 10, 150) else random.integers(0, 256, shape, dtype=np.uint8)
        for time in ("t0", "t1"):
            write(raw, time, image, index)
            write(raw, f"label_{time}", empty, index)
        write(raw, "mask", empty, index)
    write_classes(raw, "ignore")
    write_empty_sensor(raw, shape)

    prepared = prepare(tmp_path)
    manifest = json.loads((prepared / "split.json").read_text())
    assert "00000000_000" not in manifest
    assert "00000010_000" not in manifest
    assert manifest["00000150_000"] == "test"
    report = json.loads((prepared / "split_buffer.json").read_text())
    assert report["boundary_indices"] == [90, 130]
    assert report["revisit_min_inliers"] == 40
    assert {record["dropped_index"] for record in report["dropped_revisits"]} == {0, 10}
    assert all(record["inliers"] >= 40 for record in report["dropped_revisits"])
    for split, pairs in (("train", 6), ("dev", 2), ("test", 2)):
        assert report["counts"][split] == {"panorama_pairs": pairs, "views": pairs * 8}
        assert sum(value == split for value in manifest.values()) == pairs * 8
