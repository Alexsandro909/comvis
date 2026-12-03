"""Grid search each Pipeline Variant on prepared dev Image Pairs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import fmean
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from streetchange import FeatureDetector, Params, Variant, default_transient_detector
from streetchange._robust import _prepare_cues, _vote_and_clean
from streetchange.analysis import (
    _brightness_difference, _prediction, _prepare_pair, _threshold_brightness,
    _suppress_regions,
)
from streetchange.datasets import available_datasets, list_pairs, load_pair
from streetchange.scoring import _pixel_scores


def _grids(defaults):
    # The default candidate comes first, so ties keep defaults when possible.
    brightness = [
        replace(defaults, diff_threshold=t, blur_ksize=b, morph_ksize=m, min_region_area=a)
        for t, b, m, a in product((25, 45, 65), (5, 1), (3, 5), (100, 350))
    ]
    # Sweep cue floors and region cleanup with a fixed two-of-three majority.
    robust = [
        replace(
            defaults, robust_gradient_floor=g, robust_chroma_floor=c, robust_census_floor=t,
            robust_min_votes=2, morph_ksize=m, min_region_area=a,
        )
        for g, c, t in [(0.25, 6.0, 1), (0.12, 3.0, 0), (0.5, 12.0, 2)]
        for m, a in [(3, 100), (5, 100), (3, 350)]
    ]
    return {Variant.BASELINE: brightness, Variant.PLAIN: brightness, Variant.ROBUST: robust}


def _candidate_predictions(candidates, variant, prepared, gt, annotated, boxes=()):
    """Yield each scored mask while reusing work shared by the grid."""
    valid = annotated & prepared.valid
    if variant == Variant.ROBUST:
        cues = _prepare_cues(prepared.before, prepared.comparison_after, prepared.valid, candidates[0])
    else:
        differences = {
            size: _brightness_difference(prepared.before, prepared.comparison_after, size)
            for size in {p.blur_ksize for p in candidates}
        }
    for params in candidates:
        if variant == Variant.ROBUST:
            mask, scores = _vote_and_clean(cues, params)
        else:
            mask, scores = _threshold_brightness(differences[params.blur_ksize], params)
        prediction, regions = _prediction(mask, scores, prepared.valid, params)
        if boxes:
            _suppress_regions(prediction, regions, boxes, params)
        yield prediction, _pixel_scores(prediction, gt, valid)[2]


def _accumulate(totals, candidates, variant, prepared, gt, annotated, boxes=()):
    predictions = _candidate_predictions(candidates, variant, prepared, gt, annotated, boxes)
    for i, (_, f1) in enumerate(predictions):
        totals[i] += f1


def _pair_scores(pair_id, *, dataset, defaults, grids):
    pair = load_pair(dataset, pair_id)
    totals = {variant: np.zeros(len(candidates)) for variant, candidates in grids.items()}
    baseline = _prepare_pair(pair.before, pair.after, None, defaults)
    h, w = baseline.valid.shape
    gt, annotated = (
        cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        for mask in (pair.gt, pair.valid)
    )
    _accumulate(totals[Variant.BASELINE], grids[Variant.BASELINE], Variant.BASELINE,
                baseline, gt, annotated)
    transient_detector = default_transient_detector()
    before_boxes = transient_detector.detect(baseline.before)
    for detector in FeatureDetector:
        prepared = _prepare_pair(pair.before, pair.after, detector, defaults)
        _accumulate(totals[Variant.PLAIN], grids[Variant.PLAIN], Variant.PLAIN, prepared, gt, annotated)
        boxes = before_boxes + transient_detector.detect(prepared.warped_after)
        _accumulate(totals[Variant.ROBUST], grids[Variant.ROBUST], Variant.ROBUST,
                    prepared, gt, annotated, boxes)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    datasets = available_datasets()
    parser.add_argument("--dataset", choices=datasets, help="Tune on one prepared dataset (default: all)")
    parser.add_argument("--limit", type=int, default=150, help="Maximum dev Image Pairs per dataset (default: 150)")
    parser.add_argument("--seed", type=int, default=0, help="Seed for dev subsampling (default: 0)")
    parser.add_argument("--jobs", type=int, default=4, help="Image Pairs processed concurrently (default: 4)")
    parser.add_argument("--out", type=Path, default=Path("params/tuned.json"), help="Output Params JSON")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    samples = {}
    for dataset in [args.dataset] if args.dataset else datasets:
        ids = list_pairs(dataset, split="dev")
        if ids:
            samples[dataset] = sorted(Random(args.seed).sample(ids, min(len(ids), args.limit)))
    if not samples:
        parser.error("No dev Image Pairs found in the prepared datasets")

    cv2.setNumThreads(1)
    defaults = Params()
    grids = _grids(defaults)
    means = {variant: [] for variant in Variant}
    for dataset, ids in samples.items():
        totals = {variant: np.zeros(len(candidates)) for variant, candidates in grids.items()}
        score_pair = partial(_pair_scores, dataset=dataset, defaults=defaults, grids=grids)
        # Aggregate in sample order regardless of how jobs finish.
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for i, pair_scores in enumerate(pool.map(score_pair, ids), 1):
                for variant in Variant:
                    totals[variant] += pair_scores[variant]
                if i == 1 or i % 10 == 0 or i == len(ids):
                    print(f"{dataset}: {i}/{len(ids)} dev Image Pairs", flush=True)
        for variant in Variant:
            count = len(ids) if variant == Variant.BASELINE else len(ids) * len(FeatureDetector)
            means[variant].append(totals[variant] / count)

    scores = {}
    payload = {"_meta": {
        "dataset": list(samples),
        "split": "dev",
        "created": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "sample_size": {dataset: len(ids) for dataset, ids in samples.items()},
        "transient_suppression": True,
        "dev_f1": scores,
    }}
    for variant, candidates in grids.items():
        objective = list(map(fmean, zip(*means[variant])))
        best = max(range(len(objective)), key=objective.__getitem__)
        payload[variant] = candidates[best].to_dict()
        scores[variant] = {"default": objective[0], "tuned": objective[best]}
        print(f"{variant.capitalize()}: {objective[0]:.4f} -> {objective[best]:.4f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as staging:
        output = Path(staging) / args.out.name
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        output.replace(args.out)


if __name__ == "__main__":
    main()
