"""Fit and calibrate on disjoint PSCD train locations, then score on dev."""

import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from math import ceil
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.svm import LinearSVC

from prepare_pscd import BLOCK_SIZE, VEHICLE, find_raw_root, read, read_layer, view_maps
from streetchange._vehicle import MODEL_FILENAME, WINDOW, VehicleDetector, vehicle_hog
from streetchange.paths import data_dir, models_dir, results_dir


TIMES = (("before", "t0"), ("after", "t1"))
WIN_W, WIN_H = WINDOW
MIN_CALIBRATION_SCORE = -0.25
SCOPE = ("Matched against PSCD changed-vehicle annotations (IoU ≥ 0.5). "
         "Unlabelled vehicles count as false positives, so measured precision is a lower bound.")


def load_split(prepared):
    assignments = json.loads((prepared / "split.json").read_text(encoding="utf-8"))
    return {split: sorted(pair for pair, value in assignments.items() if value == split)
            for split in ("train", "dev")}


def train_partitions(pair_ids):
    # Prepared PSCD View IDs start with the panorama index, followed by the heading.
    indexed = [(int(pair_id.split("_", 1)[0]), pair_id) for pair_id in pair_ids]
    blocks = sorted({index // BLOCK_SIZE for index, _ in indexed})
    if len(blocks) < 2:
        raise ValueError("Vehicle calibration requires multiple PSCD train location blocks")
    # Reserve an extra location block at the boundary for the calibration-side buffer.
    held_out = blocks[-(ceil(0.15 * len(blocks)) + 1):]
    boundary = held_out[0] * BLOCK_SIZE
    fit_ids = [pair_id for index, pair_id in indexed if index < boundary - BLOCK_SIZE]
    calibration_ids = [pair_id for index, pair_id in indexed if index >= boundary + BLOCK_SIZE]
    if not fit_ids or not calibration_ids:
        raise ValueError("No fitting or calibration Views remain after the PSCD panorama buffer")
    return fit_ids, calibration_ids, {
        "split": "train",
        "location_blocks": sorted({int(pair_id.split("_", 1)[0]) // BLOCK_SIZE for pair_id in calibration_ids}),
        "boundary_panorama": boundary,
        "buffer_panoramas_each_side": BLOCK_SIZE,
        "n_views": len(calibration_ids),
    }


def vehicle_views(prepared, raw, pair_ids, *, exclude_both_times=False):
    """Open only the Views and raw annotations listed in the requested split."""
    groups = defaultdict(list)
    for pair_id in pair_ids:
        pair = prepared / "pairs" / pair_id
        meta = json.loads((pair / "meta.json").read_text(encoding="utf-8"))
        groups[meta["panorama_id"]].append((pair, meta["heading_deg"]))

    palette = json.loads((raw / "labels_vista2PSCD_66to11.json").read_text(encoding="utf-8"))
    classes = {label["name"]: index for index, label in enumerate(palette["labels_vista2PSCD"])}
    vehicle_id = classes[VEHICLE]
    vehicle_classes = [classes[name] for name in (VEHICLE, VEHICLE + "-group") if name in classes]
    maps = {}
    for panorama, views in groups.items():
        layers = []
        for name, time in TIMES:
            filename = f"{panorama}.png"
            with Image.open(raw / f"label_{time}" / filename) as labels_image:
                labels = np.asarray(labels_image)
            ids = read_layer(raw / f"label_instance_{time}" / filename, labels.shape)
            vehicle_pixels = np.isin(labels, vehicle_classes).astype(np.uint8)
            vehicle_ids = np.where(labels == vehicle_id, ids, 0).astype(np.uint16)
            layers.append((name, vehicle_pixels, vehicle_ids))
        occupied = layers[0][1] | layers[1][1] if exclude_both_times else None
        for name, vehicle_pixels, vehicle_ids in layers:
            if occupied is not None:
                vehicle_pixels = occupied
            shape = vehicle_pixels.shape
            if shape not in maps:
                maps[shape] = {heading: (mx, my, covered)
                               for heading, mx, my, covered in view_maps(shape)}
            for pair, heading in views:
                image = read(pair / f"{name}.png", cv2.IMREAD_COLOR)
                mx, my, covered = maps[shape][heading]
                size = image.shape[1::-1]
                # Prepared PSCD uses 1024x768. Rescale the projection grid
                # for Views prepared at another resolution (including fixtures).
                if size != mx.shape[::-1]:
                    mx, my = (cv2.resize(grid, size) for grid in (mx, my))
                    covered = cv2.resize(covered.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) != 0
                projected = [
                    cv2.remap(layer, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP)
                    for layer in (vehicle_pixels, vehicle_ids)
                ]
                for layer in projected:
                    layer[~covered] = 0
                yield image, *projected


def features(hog, gray):
    return hog.compute(np.ascontiguousarray(gray)).ravel()


def positives(prepared, train_ids, hog):
    allowed = set(train_ids)
    examples = []
    for path in sorted((prepared / "vehicles" / "train").glob("*.png")):
        pair_id, _, _ = path.stem.rsplit("_", 2)
        if pair_id not in allowed:
            continue
        crop = read(path, cv2.IMREAD_GRAYSCALE)
        crop = cv2.resize(crop, WINDOW, interpolation=cv2.INTER_AREA)
        examples.extend((features(hog, crop), features(hog, cv2.flip(crop, 1))))
    return examples


def random_negatives(views, hog, rng):
    examples = []
    for image, vehicles, _ in views:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        if height < WIN_H or width < WIN_W:
            continue
        occupied = cv2.integral(vehicles)
        count = 0
        for _ in range(32):
            # Sample vehicle-free windows at multiple sizes before resizing to HOG.
            scale = rng.uniform(1, min(4, width / WIN_W, height / WIN_H))
            w, h = round(WIN_W * scale), round(WIN_H * scale)
            x = rng.integers(0, width - w + 1)
            y = rng.integers(0, height - h + 1)
            if occupied[y+h, x+w] - occupied[y, x+w] - occupied[y+h, x] + occupied[y, x]:
                continue
            patch = cv2.resize(gray[y:y+h, x:x+w], WINDOW, interpolation=cv2.INTER_AREA)
            examples.append(features(hog, patch))
            count += 1
            if count == 4:
                break
    return examples


def fit(positive, negative):
    if not positive or not negative:
        raise ValueError("Training requires train vehicle crops and vehicle-free train windows")
    x = np.asarray(positive + negative)
    y = np.repeat([1, 0], [len(positive), len(negative)])
    classifier = LinearSVC(class_weight="balanced", C=0.01, dual=False, random_state=0)
    classifier.fit(x, y)
    return {"svm": np.concatenate((classifier.coef_[0], classifier.intercept_)).astype(np.float32),
            "threshold": 0.0}


def hard_negatives(views, hog, detector):
    examples = []
    for image, vehicles, _ in views:
        candidates = []
        for layer, points, scores in detector.windows(image, 0.0):
            if len(points) == 0:
                continue
            sx, sy = vehicles.shape[1] / layer.shape[1], vehicles.shape[0] / layer.shape[0]
            for index in np.argsort(scores)[::-1]:
                x, y = map(int, points[index])
                # Round outward to exclude every potentially overlapping annotation pixel.
                x0, y0 = int(x * sx), int(y * sy)
                x1, y1 = int(np.ceil((x + WIN_W) * sx)), int(np.ceil((y + WIN_H) * sy))
                if not vehicles[y0:y1, x0:x1].any():
                    candidates.append((scores[index], layer[y:y+WIN_H, x:x+WIN_W]))
                    break
        for _, patch in sorted(candidates, key=lambda item: item[0], reverse=True)[:3]:
            examples.append(features(hog, patch))
    return examples


def truth_boxes(ids):
    y, x = np.nonzero(ids)
    values = ids[y, x]
    boxes = []
    for instance in np.unique(values):
        xs, ys = x[values == instance], y[values == instance]
        boxes.append((xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
    return boxes


def iou(a, b):
    x, y, w, h = a
    X, Y, W, H = b
    intersection = max(0, min(x + w, X + W) - max(x, X)) * max(0, min(y + h, Y + H) - max(y, Y))
    return intersection / (w * h + W * H - intersection)


def score_photos(detector, photos):
    n_positive, n_negative, n_photos = 0, 0, 0
    events = []
    for image, _, ids in photos:
        truth = truth_boxes(ids)
        n_positive += len(truth)
        n_negative += not truth
        n_photos += 1
        for prediction in detector.detect(image):
            overlaps = [iou(prediction.bbox, box) for box in truth]
            hit = bool(overlaps and max(overlaps) >= 0.5)
            if hit:
                truth.pop(int(np.argmax(overlaps)))
            events.append((prediction.score, hit))
    return events, n_positive, n_negative, n_photos


def calibrate(detector, photos):
    detector.threshold = MIN_CALIBRATION_SCORE
    events, n_positive, _, _ = score_photos(detector, photos)

    # NMS and matching process scores in descending order, so a higher cutoff
    # simply drops the tail of the same decisions. Optimize F0.5 for precision.
    events.sort(key=lambda event: event[0], reverse=True)
    threshold = float(np.nextafter(np.float32(events[0][0]), np.float32(np.inf))) if events else 0.0
    best = (0.0, 0.0, 0.0, threshold, 0, 0)
    hits = 0
    for count, (margin, hit) in enumerate(events, 1):
        hits += hit
        if count < len(events) and margin == events[count][0]:
            continue
        precision = hits / count
        recall = hits / n_positive if n_positive else 0.0
        f_half = 1.25 * hits / (0.25 * n_positive + count)
        best = max(best, (f_half, precision, recall, margin, hits, count - hits))
    return best[3]


def evaluate(detector, photos):
    events, n_positive, n_negative, n_photos = score_photos(detector, photos)
    if not n_photos:
        raise ValueError("PSCD has no dev Views for vehicle detector evaluation")
    tp = sum(hit for _, hit in events)
    fp = len(events) - tp
    precision = tp / len(events) if events else 0.0
    recall = tp / n_positive if n_positive else 0.0
    f_half = 1.25 * tp / (0.25 * n_positive + len(events)) if tp else 0.0
    return dict(split="dev", precision=precision, recall=recall, n_positive=n_positive,
                n_negative=n_negative, n_views=n_photos // len(TIMES), n_photos=n_photos,
                threshold=detector.threshold, f0_5=f_half, scope=SCOPE,
                iou_threshold=0.5, tp=tp, fp=fp, fn=n_positive - tp)


def save(model, report, model_path, report_path):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_path.parent) as tmp:
        temporary = Path(tmp) / model_path.name
        joblib.dump(model, temporary)
        with temporary.open("rb") as saved_model:
            report["model_sha256"] = file_digest(saved_model, "sha256").hexdigest()
        temporary.replace(model_path)
    with TemporaryDirectory(dir=report_path.parent) as tmp:
        temporary = Path(tmp) / report_path.name
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(report_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=os.environ.get("PSCD_RAW_ROOT"),
                        help="Override the raw PSCD annotation directory")
    args = parser.parse_args()

    started = perf_counter()
    prepared = data_dir() / "prepared" / "pscd"
    raw = args.raw_root or find_raw_root(data_dir() / "raw" / "PSCD")
    split = load_split(prepared)
    fit_ids, calibration_ids, calibration = train_partitions(split["train"])
    hog = vehicle_hog()
    positive = positives(prepared, fit_ids, hog)
    negative = random_negatives(vehicle_views(prepared, raw, fit_ids, exclude_both_times=True),
                                hog, np.random.default_rng(0))
    model = fit(positive, negative)
    print(f"Initial training: {len(positive)} positive and {len(negative)} negative windows.", flush=True)

    mined = hard_negatives(vehicle_views(prepared, raw, fit_ids, exclude_both_times=True),
                           hog, VehicleDetector(model))
    model = fit(positive, negative + mined)
    print(f"Hard-negative mining: {len(mined)} windows. Calibrating on held-out train Views.", flush=True)

    model["threshold"] = calibrate(VehicleDetector(model), vehicle_views(prepared, raw, calibration_ids))
    calibration["threshold"] = model["threshold"]
    print(f"Calibrated threshold: {model['threshold']:.6f}. Scoring dev.", flush=True)
    report = evaluate(VehicleDetector(model), vehicle_views(prepared, raw, split["dev"]))
    report.update(n_train_positive=len(positive), n_train_random_negative=len(negative),
                  n_train_hard_negative=len(mined), calibration=calibration,
                  elapsed_s=round(perf_counter() - started, 2))
    save(model, report, models_dir() / MODEL_FILENAME, results_dir() / "detector" / "vehicle.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
