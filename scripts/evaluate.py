"""Evaluate prepared test Image Pairs and save the tables read by Evaluate."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import json
import random
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

import streetchange
from streetchange import FeatureDetector, Variant, analyze, load_params, score
from streetchange.datasets import available_datasets, list_pairs, load_pair
from streetchange.params import tuning_metadata
from streetchange.paths import results_dir
from streetchange.geometric_experiment import COLUMNS as GEOMETRIC_COLUMNS, MAGNITUDES, evaluate_view, sample_pairs
from streetchange.perturb import photometric


PHOTOMETRIC_STRENGTHS = (0, 0.25, 0.5, 0.75, 1.0)
PHOTOMETRIC_KINDS = ("brightness", "gamma", "shadow")
PHOTOMETRIC_COLUMNS = (
    "dataset", "variant", "detector", "kind", "strength", "pair_id",
    "precision", "recall", "f1", "iou",
)

METRICS = ("precision", "recall", "f1", "iou", "hit_rate")
PER_PAIR_COLUMNS = (
    "dataset", "pair_id", "variant", "detector", *METRICS, "false_alarms",
    "runtime_s", "low_confidence", "inlier_count", "inlier_ratio", "overlap",
    "n_regions", "n_suppressed", "params_id",
)
SUMMARY_COLUMNS = (
    "dataset", "variant", "detector", *METRICS, "false_alarms_per_pair",
    "mean_runtime_s", "low_confidence_rate", "n_pairs", "params_id",
)


def _resize_labels(labels, size):
    if labels.shape[::-1] == size:
        return labels
    return cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)


def _pair_row(pair, analysis):
    height, width = analysis.mask.shape
    size = (width, height)
    scores = score(
        analysis,
        _resize_labels(pair.gt.astype(np.uint8), size).astype(bool),
        _resize_labels(pair.valid.astype(np.uint8), size).astype(bool),
        gt_instances=None if pair.instances is None else _resize_labels(pair.instances, size),
    )
    registration = analysis.registration
    return {
        "dataset": pair.dataset,
        "pair_id": pair.pair_id,
        "variant": analysis.variant,
        "detector": analysis.detector if analysis.detector is not None else "none",
        **{metric: getattr(scores, metric) for metric in METRICS},
        "false_alarms": scores.false_alarms,
        "runtime_s": analysis.runtime_s,
        "low_confidence": analysis.low_confidence,
        "inlier_count": registration.inlier_count if registration else None,
        "inlier_ratio": registration.inlier_ratio if registration else None,
        "overlap": registration.overlap if registration else None,
        "n_regions": len(analysis.regions),
        "n_suppressed": len(analysis.suppressed),
        "params_id": analysis.params.id(),
    }


def _summary_row(rows):
    hit_rates = [row["hit_rate"] for row in rows if row["hit_rate"] is not None]
    return {
        **{key: rows[0][key] for key in ("dataset", "variant", "detector", "params_id")},
        **{metric: fmean(row[metric] for row in rows) for metric in METRICS[:-1]},
        "hit_rate": fmean(hit_rates) if hit_rates else None,
        "false_alarms_per_pair": fmean(row["false_alarms"] for row in rows),
        "mean_runtime_s": fmean(row["runtime_s"] for row in rows),
        "low_confidence_rate": fmean(row["low_confidence"] for row in rows),
        "n_pairs": len(rows),
    }


def _write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _photometric_pair_rows(pair, seed, combinations, params, transient_detector):
    controls = {}
    settings = {
        (variant, detector): dict(
            variant=variant, detector=detector, params=params[variant],
            transient_detector=transient_detector if variant == Variant.ROBUST else None,
        )
        for variant, detector in combinations
    }
    for key, kwargs in settings.items():
        control = analyze(pair.before, pair.after, **kwargs)
        homography = control.registration.homography if control.registration is not None else None
        controls[key] = _pair_row(pair, control), homography

    for kind in PHOTOMETRIC_KINDS:
        for strength in PHOTOMETRIC_STRENGTHS:
            after = photometric(pair.after, kind, strength, seed=seed) if strength else pair.after
            for key, kwargs in settings.items():
                row, homography = controls[key]
                if strength:
                    analysis = analyze(pair.before, after, homography=homography, **kwargs)
                    row = _pair_row(pair, analysis)
                values = {**row, "kind": kind, "strength": strength}
                yield {column: values[column] for column in PHOTOMETRIC_COLUMNS}


def _photometric_results(pairs, manifest, params, transient_detector, sample_size, orb):
    seed = 0
    samples = {
        dataset: random.Random(seed).sample(ids, min(sample_size, len(ids)))
        for dataset, ids in pairs.items() if ids
    }
    combinations = [(variant, FeatureDetector.SIFT) for variant in Variant]
    if orb:
        combinations.extend((variant, FeatureDetector.ORB) for variant in (Variant.PLAIN, Variant.ROBUST))

    rows = []
    for dataset, pair_ids in samples.items():
        for index, pair_id in enumerate(pair_ids):
            print(f"Photometric experiment: {dataset}/{pair_id}", flush=True)
            pair = load_pair(dataset, pair_id)
            rows.extend(_photometric_pair_rows(pair, index, combinations, params, transient_detector))

    provenance = {
        "created": manifest["created"], "split": manifest["split"],
        "datasets": {dataset: len(ids) for dataset, ids in samples.items()},
        "n_pairs": sum(map(len, samples.values())), "strengths": PHOTOMETRIC_STRENGTHS,
        "registration": "fixed",
        "seed": seed, "sample_size_per_dataset": sample_size, "orb": orb,
    }
    return rows, provenance


def _display_photo(photo):
    height, width = photo.shape[:2]
    scale = min(1, 1024 / max(height, width))
    if scale == 1:
        return photo
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(photo, size, interpolation=cv2.INTER_AREA)


def _overlay(before, mask, color):
    overlay = before.copy()
    overlay[mask] = (0.45 * before[mask] + 0.55 * np.array(color)).astype(np.uint8)
    return overlay


def _worst_images(pair, analysis):
    before = _display_photo(pair.before)
    height, width = before.shape[:2]
    size = (width, height)
    gt = _resize_labels(pair.gt.astype(np.uint8), size).astype(bool)
    prediction = _resize_labels(analysis.mask.astype(np.uint8), size).astype(bool)
    suppressed = before.copy()
    working_height, working_width = analysis.mask.shape
    scale_x, scale_y = width / working_width, height / working_height
    for item in analysis.suppressed:
        x, y, w, h = item.region.bbox
        left, top = int(x * scale_x), int(y * scale_y)
        right = min(width, max(left + 1, round((x + w) * scale_x)))
        bottom = min(height, max(top + 1, round((y + h) * scale_y)))
        mask = _resize_labels(item.region.mask.astype(np.uint8), (right - left, bottom - top))
        crop = suppressed[top:bottom, left:right]
        crop[mask != 0] = (128, 128, 128)
        cv2.rectangle(suppressed, (left, top), (right - 1, bottom - 1), (150, 150, 150), 1)
        label = item.label
        font = cv2.FONT_HERSHEY_SIMPLEX
        label_width = cv2.getTextSize(label, font, 0.45, 1)[0][0]
        origin = (max(0, min(left, width - label_width)), min(height - 1, max(12, top - 3)))
        cv2.putText(suppressed, label, origin, font, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(suppressed, label, origin, font, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    images = {
        "before": before,
        "after": _display_photo(pair.after),
        "gt": _overlay(before, gt, (50, 230, 50)),
        "prediction": _overlay(before, prediction, (0, 170, 255)),
        "suppressed": suppressed,
    }
    encoded = {}
    for name, image in images.items():
        success, buffer = cv2.imencode(".png", image)
        if not success:
            raise OSError(f"Cannot encode {name} for Image Pair {pair.pair_id}")
        encoded[name] = buffer.tobytes()
    return encoded


def _keep_worst(examples, count, pair, analysis, row):
    key = (row["f1"], row["pair_id"])
    if len(examples) == count and key >= examples[-1][0]:
        return
    reasons = [item.reason for item in analysis.suppressed]
    examples.append((key, {**row, "suppressed_reasons": reasons}, _worst_images(pair, analysis)))
    examples.sort(key=lambda example: example[0])
    if len(examples) > count:
        examples.pop()


def _stage_worst(directory, groups, created):
    directory.mkdir()
    for (dataset, variant, detector), examples in groups.items():
        for rank, (_, info, images) in enumerate(examples, start=1):
            folder = directory / dataset / f"{variant}-{detector}" / f"{rank}_{info['pair_id']}"
            folder.mkdir(parents=True)
            for name, image in images.items():
                (folder / f"{name}.png").write_bytes(image)
            (folder / "info.json").write_text(
                json.dumps({**info, "rank": rank, "created": created}, indent=2) + "\n",
                encoding="utf-8",
            )


def _publish_worst(staged, destination):
    # Keeping the previous tree beside the staging tree also removes obsolete ranks
    # when the TemporaryDirectory is cleaned up after a successful publication.
    previous = staged.with_name("previous")
    if destination.exists():
        destination.rename(previous)
    try:
        staged.rename(destination)
    except OSError:
        if previous.exists():
            previous.rename(destination)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = available_datasets()
    parser.add_argument("--dataset", choices=datasets, help="Evaluate one prepared dataset")
    parser.add_argument("--limit", type=int, help="Maximum test Image Pairs per dataset")
    parser.add_argument("--worst-count", type=int, default=5,
                        help="Lowest-F1 test Image Pairs to save per combination (default: 5)")
    parser.add_argument("--skip-geometric", action="store_true", help="Skip the geometric experiment")
    parser.add_argument("--geometric-sample-size", type=int, default=20,
                        help="Maximum dev Image Pairs per dataset (default: 20)")
    parser.add_argument(
        "--out", type=Path,
        help="Results root containing the eval and synthetic folders (default: results)",
    )
    parser.add_argument("--skip-photometric", action="store_true", help="Skip the photometric experiment")
    parser.add_argument("--photometric-sample", type=int, default=20, help="Test Image Pairs sampled per dataset")
    parser.add_argument("--skip-photometric-orb", action="store_true", help="Skip ORB in the photometric experiment")
    args = parser.parse_args()
    if args.photometric_sample < 1:
        parser.error("--photometric-sample must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.worst_count < 1:
        parser.error("--worst-count must be a positive integer")
    if args.geometric_sample_size < 1:
        parser.error("--geometric-sample-size must be a positive integer")
    partial = args.limit is not None or args.dataset is not None
    root = args.out if args.out is not None else results_dir()
    directory = root / ("eval-partial" if partial else "eval")
    synthetic = root / ("synthetic-partial" if partial else "synthetic")
    worst = root / ("worst-partial" if partial else "worst")

    selected = [args.dataset] if args.dataset else datasets
    pairs = {dataset: list_pairs(dataset, split="test")[:args.limit] for dataset in selected}
    total = sum(map(len, pairs.values()))
    if not total:
        parser.error("No test Image Pairs found in the prepared datasets")

    start = perf_counter()
    created = datetime.now(timezone.utc).isoformat()
    params = {variant: load_params(variant) for variant in Variant}
    tuning = tuning_metadata(params)
    combinations = {
        variant: list(FeatureDetector) if variant != Variant.BASELINE else [FeatureDetector.SIFT]
        for variant in Variant
    }
    transient_detector = streetchange.default_transient_detector()

    print(f"Evaluating {total} test Image Pairs", flush=True)
    groups = defaultdict(list)
    worst_groups = defaultdict(list)
    rows = []
    completed = 0
    for dataset, pair_ids in pairs.items():
        for pair_id in pair_ids:
            pair = load_pair(dataset, pair_id)
            for variant, detectors in combinations.items():
                for detector in detectors:
                    try:
                        analysis = analyze(
                            pair.before, pair.after, variant=variant, detector=detector,
                            params=params[variant],
                            transient_detector=transient_detector if variant == Variant.ROBUST else None,
                        )
                    except NotImplementedError as error:
                        # An enum member can precede its implementation. Only skip when
                        # Analysis explicitly reports it unavailable on the first attempt.
                        if completed or detector != detectors[0]:
                            raise
                        print(f"Skipping {variant}: {error}", flush=True)
                        detectors.clear()
                        break
                    row = _pair_row(pair, analysis)
                    rows.append(row)
                    key = (dataset, variant, row["detector"])
                    groups[key].append(row)
                    _keep_worst(worst_groups[key], args.worst_count, pair, analysis, row)
            completed += 1
            if completed == 1 or completed % 10 == 0 or completed == total:
                print(f"{completed}/{total} Image Pairs ({dataset}: {pair_id})", flush=True)

    model_sha = transient_detector.vehicle_model_sha256
    manifest = {
        "created": created,
        "split": "test",
        "limit": args.limit,
        "dataset_filter": args.dataset,
        "worst_count": args.worst_count,
        "vehicle_model": {"loaded": model_sha is not None, "sha256": model_sha},
        "datasets": [dataset for dataset, pair_ids in pairs.items() if pair_ids],
        "params": {
            variant: {**params[variant].to_dict(), "id": params[variant].id()}
            for variant, detectors in combinations.items() if detectors
        },
    }
    if tuning:
        manifest["tuning"] = tuning

    geometric_rows = []
    sample = []
    if not args.skip_geometric:
        candidates = {dataset: list_pairs(dataset, split="dev") for dataset in selected}
        sample = sample_pairs(candidates, sample_size=min(args.geometric_sample_size, args.limit)
                              if args.limit else args.geometric_sample_size)
        for dataset, pair_id in sample:
            print(f"Geometric experiment: {dataset}/{pair_id}", flush=True)
            pair = load_pair(dataset, pair_id)
            geometric_rows.extend(evaluate_view(pair.before, f"{dataset}/{pair_id}", params=params[Variant.PLAIN]))
        if not sample:
            print("No dev Image Pairs available for the geometric experiment", flush=True)

    photometric_rows = []
    if not args.skip_photometric:
        photometric_rows, photometric_provenance = _photometric_results(
            pairs, manifest, params, transient_detector, args.photometric_sample, not args.skip_photometric_orb,
        )

    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        staging = Path(stack.enter_context(TemporaryDirectory(dir=directory)))
        worst_staging = Path(stack.enter_context(TemporaryDirectory(dir=root))) / "worst"
        _stage_worst(worst_staging, worst_groups, created)
        (staging / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        _write_csv(staging / "per_pair.csv", PER_PAIR_COLUMNS, rows)
        _write_csv(staging / "summary.csv", SUMMARY_COLUMNS, map(_summary_row, groups.values()))
        synthetic_files = []
        if geometric_rows or photometric_rows:
            synthetic.mkdir(parents=True, exist_ok=True)
            synthetic_staging = Path(stack.enter_context(TemporaryDirectory(dir=synthetic)))
        if geometric_rows:
            _write_csv(synthetic_staging / "geometric.csv", GEOMETRIC_COLUMNS, geometric_rows)
            counts = {dataset: sum(d == dataset for d, _ in sample) for dataset in selected}
            provenance = {
                "created": created,
                "datasets": {d: n for d, n in counts.items() if n},
                "split": "dev",
                "n_pairs": len(sample),
                "magnitudes": MAGNITUDES,
                "sample_size_per_dataset": args.geometric_sample_size,
                "seed": 0,
            }
            (synthetic_staging / "geometric.json").write_text(
                json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
            synthetic_files.extend(("geometric.csv", "geometric.json"))
        if photometric_rows:
            _write_csv(synthetic_staging / "photometric.csv", PHOTOMETRIC_COLUMNS, photometric_rows)
            (synthetic_staging / "photometric.json").write_text(
                json.dumps(photometric_provenance, indent=2) + "\n", encoding="utf-8")
            synthetic_files.extend(("photometric.csv", "photometric.json"))

        _publish_worst(worst_staging, worst)
        for name in ("per_pair.csv", "summary.csv"):

            (staging / name).replace(directory / name)
        for name in synthetic_files:
            (synthetic_staging / name).replace(synthetic / name)
        if not geometric_rows:
            for name in ("geometric.json", "geometric.csv"):
                (synthetic / name).unlink(missing_ok=True)
        (staging / "run.json").replace(directory / "run.json")
    print(f"Saved {len(rows)} results to {directory} in {perf_counter() - start:.2f} s", flush=True)
    if geometric_rows:
        print(f"Saved geometric results to {synthetic}", flush=True)


if __name__ == "__main__":
    main()
