"""Evaluate Registration on synthetic geometric perturbations of dev Views."""

import cv2
import random

from . import FeatureDetector, Variant, analyze, corner_error, load_params
from .perturb import geometric

MAGNITUDES = {"translation": (0, 10, 25, 50), "rotation": (0, 5, 10, 20),
              "scale": (1.0, 0.9, 1.1, 1.2)}
COLUMNS = ("detector", "kind", "magnitude", "pair_id", "corner_error_px", "success", "runtime_s")


def sample_pairs(candidates, *, sample_size=20, seed=0):
    """Select a reproducible sample independently for each dataset."""
    rng = random.Random(seed)
    result = []
    for dataset, pairs in sorted(candidates.items()):
        choices = sorted(pairs)
        rng.shuffle(choices)
        result.extend((dataset, pair_id) for pair_id in choices[:sample_size])
    return result


def evaluate_view(image, pair_id, *, params=None, magnitudes=MAGNITUDES):
    """Perturb at Analysis working resolution, so both homographies share coordinates."""
    if params is None:
        params = load_params(Variant.PLAIN)
    height, width = image.shape[:2]
    ratio = params.working_long_side / max(height, width)
    size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    interpolation = cv2.INTER_AREA if ratio <= 1 else cv2.INTER_LINEAR
    before = cv2.resize(image, size, interpolation=interpolation) if size != (width, height) else image
    rows = []
    for kind, values in magnitudes.items():
        for magnitude in values:
            after, truth = geometric(before, kind, magnitude)
            for detector in FeatureDetector:
                analysis = analyze(before, after, variant=Variant.PLAIN, detector=detector, params=params)
                registration = analysis.registration
                if registration is None or registration.inlier_count == 0 or registration.homography is None:
                    error, success = float("inf"), False
                else:
                    error, success = corner_error(registration.homography, truth, size)
                rows.append(dict(detector=detector, kind=kind, magnitude=magnitude, pair_id=pair_id,
                                 corner_error_px=error, success=success, runtime_s=analysis.runtime_s))
    return rows
