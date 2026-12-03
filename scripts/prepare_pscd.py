"""Prepare PSCD Views for Inspect, evaluation, and detector training."""

import argparse
from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from streetchange.paths import data_dir


WIDTH, HEIGHT = 1024, 768
HEADINGS = range(0, 360, 45)
BLOCK_SIZE = 10
# Maximum per-channel temporal standard deviation on the 0–255 scale.
# Lower thresholds in a PSCD pilot excluded the footprint from the View FOV.
SENSOR_STD_THRESHOLD = 40.0
VEHICLE = "moving-object--vehicle"
TRANSIENT_LABELS = {
    VEHICLE, "moving-object--vehicle-group", "human", "group-of-human", "human-in-vehicle"
}

# Sakurada et al. (ICRA 2020), https://arxiv.org/abs/1811.11985
# and https://sakuradaken.net/pscd/ describe t0/t1 as the Before/After,
# mask_t0/t1 as per-time Change, label_t0/t1 as per-time semantic Change,
# label_instance_t0/t1 as per-time instance IDs, attribute_t0/t1 as
# 2D/3D annotations, and privacy_mask_t0/t1 as privacy exclusions.
# The released mask is the union of mask_t0 and mask_t1. The two palette
# JSON files explain the original 11 classes and the reduced 8 classes
# used by label_t0_integ and label_t1_integ. Use the original labels to
# distinguish individual vehicles from groups.
# PSCD sky is scored wherever it shares the Ignore label with unchanged street pixels and no other exclusion applies.
VALID_NOTE = (
    "PSCD sky is scored wherever it shares the Ignore label with unchanged street pixels "
    "and no other exclusion applies."
)


def find_raw_root(base):
    candidates = {base, *(folder.parent for folder in base.rglob("t0"))}
    roots = [root for root in candidates if (root / "t0").is_dir() and (root / "t1").is_dir()]
    if len(roots) != 1:
        raise ValueError(f"Expected one PSCD root under {base}; pass --raw-root")
    return roots[0]


def view_maps(shape):
    height, width = shape
    # The released 4096x1152 PNGs start at row 384 of a 4096x2048 sphere.
    # https://sakuradaken.net/pscd/static/images/trim.jpeg
    full_height = width / 2
    if (height, width) == (1152, 4096):
        top = 384
    elif height == full_height:
        top = 0
    else:
        raise ValueError(f"Unsupported PSCD panorama dimensions: {width}x{height}")

    # A horizontal 90-degree field of view gives a focal length of WIDTH / 2
    # for square pixels. Longitude zero is at the panorama's centre.
    x = (np.arange(WIDTH) + 0.5 - WIDTH / 2) / (WIDTH / 2)
    y = (HEIGHT / 2 - np.arange(HEIGHT) - 0.5) / (WIDTH / 2)
    lon = np.arctan(x)[None, :]
    lat = np.arctan(y[:, None] / np.sqrt(1 + x**2))
    map_y = (0.5 - lat / np.pi) * full_height - 0.5 - top
    covered = (map_y >= -0.5) & (map_y < height - 0.5)
    map_y = np.clip(map_y, 0, height - 1).astype(np.float32)
    for heading in HEADINGS:
        map_x = ((lon + np.deg2rad(heading)) / (2 * np.pi) + 0.5) * width - 0.5
        yield heading, np.broadcast_to(map_x, (HEIGHT, WIDTH)).astype(np.float32), map_y, covered


def read(path, flags):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def write(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def semantic_classes(raw, names):
    path = raw / "labels_vista2PSCD_66to11.json"
    if not path.is_file():
        raise ValueError(f"Missing PSCD semantic class definitions: {path}")
    for time in ("t0", "t1"):
        folder = raw / f"label_{time}"
        missing = set(names) - {file.name for file in folder.glob("*.png")}
        if missing:
            raise ValueError(f"Missing PSCD semantic labels: {folder / min(missing)}")
    labels = json.loads(path.read_text(encoding="utf-8"))["labels_vista2PSCD"]
    return {label["name"]: index for index, label in enumerate(labels)}


def read_layer(path, shape, *, optional=False):
    if optional and not path.exists():
        return None
    # Preserve palette indices, which OpenCV would expand to colours.
    with Image.open(path) as image:
        layer = np.asarray(image)
    if layer.shape != shape:
        raise ValueError(f"Expected a single-channel PSCD layer of shape {shape}: {path}")
    return layer


def sensor_footprint(raw, output, first_name, train_names, published_mask):
    first = read(raw / "t0" / first_name, cv2.IMREAD_COLOR)
    if published_mask.is_file():
        mask = read(published_mask, cv2.IMREAD_GRAYSCALE)
        height, width = first.shape[:2]
        footprint = cv2.resize((mask >= 128).astype(np.uint8), (width, height),
                               interpolation=cv2.INTER_NEAREST) != 0
        save_sensor(output, footprint, first, "Published")
        return footprint
    supplied = read_layer(raw / "sensor_mask.png", first.shape[:2], optional=True)
    if supplied is not None:
        return supplied != 0

    if not train_names:
        raise ValueError("Cannot estimate PSCD sensor footprint without retained train panoramas")
    first = read(raw / "t0" / train_names[0], cv2.IMREAD_COLOR)
    # Estimate from both times of the retained train panorama pairs.
    totals = np.zeros(first.shape, np.float64)
    squares = np.zeros_like(totals)
    for time in ("t0", "t1"):
        for name in train_names:
            path = raw / time / name
            image = read(path, cv2.IMREAD_COLOR)
            if image.shape != first.shape:
                raise ValueError(f"Cannot estimate PSCD sensor footprint: dimensions differ at {path}")
            cv2.accumulate(image, totals)
            cv2.accumulateSquare(image, squares)
    count = 2 * len(train_names)
    mean = totals / count
    variance = squares / count - mean**2
    stable = (variance.max(axis=2) <= SENSOR_STD_THRESHOLD**2).astype(np.uint8)
    _, components = cv2.connectedComponents(stable, connectivity=8)
    bottom = np.unique(components[-1])
    connected = np.isin(components, bottom[bottom != 0]).astype(np.uint8)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_hulls = np.zeros_like(connected)
    for contour in contours:
        cv2.fillConvexPoly(filled_hulls, cv2.convexHull(contour), 1)
    footprint = cv2.dilate(filled_hulls, np.ones((17, 17), np.uint8)) != 0
    save_sensor(output, footprint, mean.round().astype(np.uint8), "Estimated")
    return footprint


def save_sensor(output, footprint, composite, source):
    write(output / "sensor_mask.png", footprint.astype(np.uint8) * 255)
    composite[footprint] = 0.45 * composite[footprint] + 0.55 * np.array([0, 0, 255])
    write(output / "sensor_composite.png", composite)
    print(f"{source} sensor footprint: {footprint.mean():.4%} of panorama pixels", flush=True)


SPLITS = ("train", "dev", "test")
TARGET_SHARES = (0.60, 0.20, 0.20)


def partition_indices(indices, boundaries, buffer):
    return {
        index: SPLITS[sum(index >= boundary for boundary in boundaries)]
        for index in indices
        if all(not boundary - buffer <= index < boundary + buffer for boundary in boundaries)
    }


def revisit_drops(partitions, matches):
    sizes = Counter(partitions.values())
    revisits = []
    for (first, second), inliers in sorted(matches.items()):
        first_split, second_split = partitions.get(first), partitions.get(second)
        if first_split is None or second_split is None or first_split == second_split:
            continue

        def priority(split):
            return split == "train", sizes[split], split == "test"

        dropped, partner = (first, second) if priority(first_split) > priority(second_split) else (second, first)
        revisits.append({"dropped_index": dropped, "partner_index": partner, "inliers": inliers})
    return revisits


def retained_partitions(partitions, revisits):
    dropped = {record["dropped_index"] for record in revisits}
    return {index: split for index, split in partitions.items() if index not in dropped}


def split_error(partitions):
    sizes = Counter(partitions.values())
    total = len(partitions) or 1
    errors = [abs(sizes[split] / total - target) for split, target in zip(SPLITS, TARGET_SHARES)]
    return max(errors), sum(errors)


def choose_split(raw, names, buffer, min_inliers):
    indices = sorted(int(Path(name).stem) for name in names)
    blocks = sorted({index // BLOCK_SIZE * BLOCK_SIZE for index in indices})
    first = max(1, round(len(blocks) * 0.6))
    second = round(len(blocks) * 0.8)
    preferred = tuple(blocks[i] for i in sorted({first, second}) if i < len(blocks))
    options = [
        boundaries for boundaries in combinations(blocks[1:], 2)
        if len(set(partition_indices(indices, boundaries, buffer).values())) == 3
    ]
    if not options:
        options = [preferred]

    features = panorama_features(raw, names) if len(blocks) > 1 else {}
    checked = {}
    confirmed = {}
    best = None
    # Reuse confirmed geometry to predict post-drop counts at new boundaries.
    # Re-query each selected split because a different gallery can reveal new revisits.
    for _ in range(min(6, len(options))):
        def predicted_error(boundaries):
            partitions = partition_indices(indices, boundaries, buffer)
            retained = retained_partitions(partitions, revisit_drops(partitions, confirmed))
            return split_error(retained), boundaries != preferred, boundaries

        boundaries = min(options, key=predicted_error)
        options.remove(boundaries)
        partitions = partition_indices(indices, boundaries, buffer)
        confirmed.update(find_revisits(features, partitions, min_inliers, checked))
        revisits = revisit_drops(partitions, confirmed)
        retained = retained_partitions(partitions, revisits)
        error = split_error(retained)
        if best is None or error < best[0]:
            best = error, boundaries, partitions, revisits
        if error[0] <= 0.03:
            break
    _, boundaries, partitions, revisits = best
    return boundaries, set(indices) - partitions.keys(), revisits, retained_partitions(partitions, revisits)


def revisit_inliers(first, second):
    points_a, descriptors_a = first
    points_b, descriptors_b = second
    matches = cv2.BFMatcher().knnMatch(descriptors_a, descriptors_b, k=2)
    # The panorama match allows more appearance change than registration.
    good = [a for a, b in matches if a.distance < 0.88 * b.distance]
    if len(good) < 4:
        return 0
    source = points_a[[match.queryIdx for match in good]]
    target = points_b[[match.trainIdx for match in good]]
    _, mask = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 4.0)
    return int(mask.sum()) if mask is not None else 0


def panorama_features(raw, names):
    sift = cv2.SIFT_create(nfeatures=1800)
    features = {}
    for name in names:
        image = read(raw / "t0" / name, cv2.IMREAD_GRAYSCALE)
        height, width = image.shape
        if width > 1024:
            image = cv2.resize(image, (1024, round(1024 * height / width)), interpolation=cv2.INTER_AREA)
        keypoints, descriptors = sift.detectAndCompute(image, None)
        if descriptors is not None and len(descriptors) >= 2:
            features[int(Path(name).stem)] = np.float32([kp.pt for kp in keypoints]), descriptors

    return features


def find_revisits(features, partitions, min_inliers, checked):
    split_sizes = Counter(partitions.values())
    if len(split_sizes) < 2:
        return {}
    features = {index: feature for index, feature in features.items() if index in partitions}

    # Compare nearby cross-boundary indices directly. Rank longer-distance
    # candidates by feature votes to keep full geometric checks tractable.
    candidates = {
        (first, second) for first in features for second in features
        if 0 < second - first <= 48 and partitions[first] != partitions[second]
    }
    for split in split_sizes:
        targets = [index for index in features if partitions[index] == split]
        if not targets:
            continue
        gallery = [features[index][1] for index in targets]
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
        matcher.add(gallery)
        matcher.train()
        neighbors = min(8, sum(len(descriptors) for descriptors in gallery))
        for index, (_, descriptors) in features.items():
            if partitions[index] == split:
                continue
            matches = matcher.knnMatch(descriptors, k=neighbors)
            votes = Counter(target for row in matches for target in {match.imgIdx for match in row})
            for target, votes_for_target in votes.most_common(12):
                if votes_for_target >= 8:
                    candidates.add(tuple(sorted((index, targets[target]))))

    print(f"Checking {len(candidates)} cross-split revisit candidates", flush=True)
    revisits = {}
    for first, second in sorted(candidates):
        pair = first, second
        if pair not in checked:
            checked[pair] = max(
                revisit_inliers(features[first], features[second]),
                revisit_inliers(features[second], features[first]),
            )
        if checked[pair] >= min_inliers:
            revisits[pair] = checked[pair]
    return revisits


def write_vehicle_crops(directory, pair_id, time, image, instances, vehicles, valid, min_size):
    vehicle_pixels = vehicles & (instances != 0)
    count = 0
    for instance_id in np.unique(instances[vehicle_pixels]):
        ys, xs = np.where(vehicle_pixels & (instances == instance_id))
        left, right = xs.min(), xs.max() + 1
        top, bottom = ys.min(), ys.max() + 1
        width, height = right - left, bottom - top
        if min(width, height) < min_size or not 0.5 <= width / height <= 4.0:
            continue
        # Skip instances cut off at the edge of a View, and private pixels.
        if left == 0 or top == 0 or right == WIDTH or bottom == HEIGHT:
            continue
        if not valid[top:bottom, left:right].all():
            continue
        write(directory / f"{pair_id}_{time}_{instance_id}.png", image[top:bottom, left:right])
        count += 1
    return count


def change_instances(before, after, gt):
    # The source IDs are local to each time. Keep Before where the
    # annotations overlap, as the prepared map is in Before coordinates.
    before = np.where(gt != 0, before, 0)
    after_only = (gt != 0) & (before == 0) & (after != 0)
    labels = np.zeros(before.shape, np.uint16)
    before_pixels = before != 0
    before_ids, before_inverse = np.unique(before[before_pixels], return_inverse=True)
    after_ids, after_inverse = np.unique(after[after_only], return_inverse=True)
    if len(before_ids) + len(after_ids) > np.iinfo(np.uint16).max:
        raise ValueError("Too many Change instances in a PSCD View")
    labels[before_pixels] = before_inverse + 1
    labels[after_only] = after_inverse + len(before_ids) + 1
    return labels


def prepare(raw, output, *, min_vehicle_size, split_buffer, published_mask, revisit_min_inliers):
    names = sorted(p.name for p in (raw / "t0").glob("*.png"))
    if not names or names != sorted(p.name for p in (raw / "t1").glob("*.png")):
        raise ValueError("PSCD t0 and t1 must contain matching PNG filenames")
    classes = semantic_classes(raw, names)
    transient_ids = [classes[label] for label in TRANSIENT_LABELS if label in classes]
    # The released Change labels merge sky and void into Ignore, which also
    # covers unchanged streets. Only dedicated exclusion classes identify them.
    excluded_ids = [
        index for label, index in classes.items()
        if label.startswith("void--") or label in {
            "nature--sky", "sky", "void", "unlabeled", "unlabelled", "unannotated"
        }
    ]
    crop_dir = output / "vehicles" / "train"
    crop_dir.mkdir(parents=True)
    crop_count = 0
    boundaries, dropped, revisits, partitions = choose_split(raw, names, split_buffer, revisit_min_inliers)
    train_names = [name for name in names if partitions.get(int(Path(name).stem)) == "train"]
    sensor = sensor_footprint(raw, output, names[0], train_names, published_mask)
    revisit_drops = {record["dropped_index"] for record in revisits}
    print(f"Cross-split revisits: dropped {len(revisit_drops)} panoramas "
          f"from {len(revisits)} confirmed matches", flush=True)
    split = {}
    maps = {}
    for name in names:
        index = Path(name).stem
        if int(index) not in partitions:
            continue
        before, after = (read(raw / time / name, cv2.IMREAD_COLOR) for time in ("t0", "t1"))
        gt = read(raw / "mask" / name, cv2.IMREAD_GRAYSCALE)
        if before.shape != after.shape or gt.shape != before.shape[:2]:
            raise ValueError(f"Mismatched panorama and mask dimensions for {name}")
        gt = gt != 0
        valid = ~sensor
        instances = []
        vehicles = []
        for time in ("t0", "t1"):
            labels = read_layer(raw / f"label_{time}" / name, gt.shape)
            gt &= ~np.isin(labels, transient_ids)
            if excluded_ids:
                valid &= ~np.isin(labels, excluded_ids)
            vehicles.append((labels == classes.get(VEHICLE, -1)).astype(np.uint8))
            instances.append(read_layer(raw / f"label_instance_{time}" / name, gt.shape, optional=True))
            privacy = read_layer(raw / f"privacy_mask_{time}" / name, gt.shape, optional=True)
            if privacy is not None:
                valid &= privacy == 0
        gt = gt.astype(np.uint8) * 255
        valid = valid.astype(np.uint8) * 255
        block = int(index) // BLOCK_SIZE
        if gt.shape not in maps:
            maps[gt.shape] = list(view_maps(gt.shape))
        for heading, map_x, map_y, covered in maps[gt.shape]:
            def project(image, interpolation=cv2.INTER_NEAREST):
                view = cv2.remap(image, map_x, map_y, interpolation, borderMode=cv2.BORDER_WRAP)
                view[~covered] = 0
                return view

            pair_id = f"{index}_{heading:03}"
            directory = output / "pairs" / pair_id
            directory.mkdir(parents=True, exist_ok=True)
            before_view = project(before, cv2.INTER_LINEAR)
            after_view = project(after, cv2.INTER_LINEAR)
            gt_view, valid_view = project(gt), project(valid)
            write(directory / "before.png", before_view)
            write(directory / "after.png", after_view)
            write(directory / "gt.png", gt_view)
            write(directory / "valid.png", valid_view)
            if all(layer is not None for layer in instances):
                before_ids, after_ids = (project(layer) for layer in instances)
                write(directory / "instances.png", change_instances(before_ids, after_ids, gt_view))
                if partitions[int(index)] == "train":
                    for time, image, ids, vehicle_mask in zip(
                        ("before", "after"), (before_view, after_view), (before_ids, after_ids), vehicles
                    ):
                        crop_count += write_vehicle_crops(
                            crop_dir, pair_id, time, image, ids,
                            project(vehicle_mask) != 0, valid_view, min_vehicle_size,
                        )
            meta = {
                "dataset": "pscd",
                "pair_id": pair_id,
                "location": f"panorama-index-block-{block:03}",
                "panorama_id": index,
                "heading_deg": heading,
                "valid_note": VALID_NOTE,
            }
            (directory / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
            split[pair_id] = partitions[int(index)]
    (output / "split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    panorama_counts = Counter(partitions.values())
    view_counts = Counter(split.values())
    buffer_metadata = {
        "counts": {
            partition: {"panorama_pairs": panorama_counts[partition], "views": view_counts[partition]}
            for partition in SPLITS
        },
        "panoramas_each_side": split_buffer,
        "boundary_indices": boundaries,
        "dropped_indices": sorted(dropped),
        "revisit_min_inliers": revisit_min_inliers,
        "dropped_revisits": revisits,
    }
    (output / "split_buffer.json").write_text(json.dumps(buffer_metadata, indent=2) + "\n", encoding="utf-8")
    for partition in SPLITS:
        print(f"{partition}: {panorama_counts[partition]} panorama pairs, {view_counts[partition]} Views")
    print(f"Total: {len(split)} Views, {crop_count} vehicle instance crops")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=os.environ.get("PSCD_RAW_ROOT"))
    parser.add_argument("--min-vehicle-size", type=int, default=32, help="Minimum crop short side in pixels")
    parser.add_argument("--split-buffer", type=int, default=BLOCK_SIZE,
                        help="Panorama indices to drop on each side of each split boundary")
    parser.add_argument("--revisit-min-inliers", type=int, default=40,
                        help="Minimum RANSAC inliers for a cross-split revisit (default: 40)")
    args = parser.parse_args()
    if args.min_vehicle_size < 1:
        parser.error("--min-vehicle-size must be positive")
    if args.split_buffer < 0:
        parser.error("--split-buffer must be nonnegative")
    if args.revisit_min_inliers < 4:
        parser.error("--revisit-min-inliers must be at least 4")
    data = data_dir()
    raw = args.raw_root or find_raw_root(data / "raw" / "PSCD")
    output = data / "prepared" / "pscd"
    if output.exists():
        parser.error(f"{output} already exists. Move it aside before preparing PSCD again.")
    start = perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pscd-", dir=output.parent) as staging:
        prepared = Path(staging) / "pscd"
        prepare(raw, prepared, min_vehicle_size=args.min_vehicle_size, split_buffer=args.split_buffer,
                published_mask=data / "raw" / "PSCD" / "sensor_mask.jpeg",
                revisit_min_inliers=args.revisit_min_inliers)
        prepared.rename(output)
    print(f"Runtime: {perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
