"""Evaluate prepared test Image Pairs and save the tables read by Evaluate."""

import argparse
from collections import defaultdict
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
from streetchange.paths import results_dir
from streetchange.perturb import photometric


PHOTOMETRIC_COLUMNS = ("dataset", "variant", "detector", "kind", "strength", "pair_id", "precision", "recall", "f1", "iou")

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
        # Analysis supplies an empty list until Transient Object suppression is available.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = available_datasets()
    parser.add_argument("--dataset", choices=datasets, help="Evaluate one prepared dataset")
    parser.add_argument("--limit", type=int, help="Maximum test Image Pairs per dataset")
    parser.add_argument(
        "--out", type=Path,
        help="Output directory (default: results/eval for full runs, results/eval-partial for partial runs)",
    )
    parser.add_argument("--skip-photometric", action="store_true", help="Skip the photometric experiment")
    parser.add_argument("--photometric-sample", type=int, default=20, help="Test Image Pairs sampled per dataset")
    parser.add_argument("--photometric-orb", action="store_true", help="Also evaluate ORB")
    args = parser.parse_args()
    if args.photometric_sample < 1:
        parser.error("--photometric-sample must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    selected = [args.dataset] if args.dataset else datasets
    pairs = {dataset: list_pairs(dataset, split="test")[:args.limit] for dataset in selected}
    total = sum(map(len, pairs.values()))
    if not total:
        parser.error("No test Image Pairs found in the prepared datasets")

    start = perf_counter()
    created = datetime.now(timezone.utc).isoformat()
    params = {variant: load_params(variant) for variant in Variant}
    combinations = {
        variant: list(FeatureDetector) if variant != Variant.BASELINE else [FeatureDetector.SIFT]
        for variant in Variant
    }
    # The detector factory is exported once Transient Object suppression is available.
    detector_factory = getattr(streetchange, "default_transient_detector", None)
    transient_detector = detector_factory() if detector_factory else None

    print(f"Evaluating {total} test Image Pairs", flush=True)
    groups = defaultdict(list)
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
                    groups[dataset, variant, row["detector"]].append(row)
            completed += 1
            if completed == 1 or completed % 10 == 0 or completed == total:
                print(f"{completed}/{total} Image Pairs ({dataset}: {pair_id})", flush=True)

    if not args.skip_photometric:
        synthetic_rows = []
        for dataset, pair_ids in pairs.items():
            sample = random.Random(0).sample(pair_ids, min(args.photometric_sample, len(pair_ids)))
            for index, pair_id in enumerate(sample):
                pair = load_pair(dataset, pair_id)
                for kind in ("brightness", "gamma", "shadow"):
                    for strength in (0, 0.25, 0.5, 0.75, 1.0):
                        after = photometric(pair.after, kind, strength, seed=index)
                        for variant in Variant:
                            detectors = [FeatureDetector.SIFT]
                            if variant != Variant.BASELINE and args.photometric_orb:
                                detectors.append(FeatureDetector.ORB)
                            for detector in detectors:
                                analysis = analyze(pair.before, after, variant=variant, detector=detector,
                                                   params=params[variant], transient_detector=transient_detector if variant == Variant.ROBUST else None)
                                row = _pair_row(pair, analysis)
                                synthetic_rows.append({key: value for key, value in {
                                    **row, "kind": kind, "strength": strength}.items()
                                    if key in PHOTOMETRIC_COLUMNS})
                print(f"Photometric: {dataset} {pair_id}", flush=True)
        synthetic_dir = (args.out if args.out is not None else results_dir()) / ("synthetic-partial" if args.limit is not None or args.dataset is not None else "synthetic")
        synthetic_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(synthetic_dir / "photometric.csv", PHOTOMETRIC_COLUMNS, synthetic_rows)
        (synthetic_dir / "photometric.json").write_text(json.dumps({
            "created": created, "split": "test", "n_pairs": sum(min(args.photometric_sample, len(ids)) for ids in pairs.values()), "strengths": [0, 0.25, 0.5, 0.75, 1.0], "seed": 0, "sample_per_dataset": args.photometric_sample,
            "orb": args.photometric_orb, "datasets": list(pairs), "limit": args.limit,
            "dataset_filter": args.dataset, "params": {v: {**p.to_dict(), "id": p.id()} for v, p in params.items()}
        }, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "created": created,
        "split": "test",
        "limit": args.limit,
        "dataset_filter": args.dataset,
        "datasets": [dataset for dataset, pair_ids in pairs.items() if pair_ids],
        "params": {
            variant: {**params[variant].to_dict(), "id": params[variant].id()}
            for variant, detectors in combinations.items() if detectors
        },
    }
    partial = args.limit is not None or args.dataset is not None
    directory = args.out if args.out is not None else results_dir() / (
        "eval-partial" if partial else "eval"
    )
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as staging:
        staging = Path(staging)
        (staging / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        _write_csv(staging / "per_pair.csv", PER_PAIR_COLUMNS, rows)
        _write_csv(staging / "summary.csv", SUMMARY_COLUMNS, map(_summary_row, groups.values()))
        for name in ("run.json", "per_pair.csv", "summary.csv"):
            (staging / name).replace(directory / name)
    print(f"Saved {len(rows)} results to {directory} in {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
