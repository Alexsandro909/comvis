from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from ._direction import classify_directions
from ._regions import extract_regions
from ._registration import register
from ._robust import compare_robust
from .params import Params, load_params
from .types import Analysis, FeatureDetector, RegistrationQuality, TransientObjectDetector, Variant


@dataclass(frozen=True, eq=False)
class _PreparedPair:
    before: np.ndarray
    warped_after: np.ndarray
    comparison_after: np.ndarray
    valid: np.ndarray
    registration: RegistrationQuality | None
    low_confidence: bool
    scale: float


def analyze(
    before: np.ndarray,
    after: np.ndarray,
    *,
    variant: Variant = Variant.ROBUST,
    detector: FeatureDetector = FeatureDetector.SIFT,
    params: Params | None = None,
    transient_detector: TransientObjectDetector | None = None,
) -> Analysis:
    """Analyze an Image Pair in working Before coordinates."""
    start = perf_counter()
    if params is None:
        params = load_params(variant)

    pair = _prepare_pair(before, after, detector if variant != Variant.BASELINE else None, params)
    if variant == Variant.ROBUST:
        mask, scores = compare_robust(pair.before, pair.comparison_after, pair.valid, params)
    else:
        difference = _brightness_difference(pair.before, pair.comparison_after, params.blur_ksize)
        mask, scores = _threshold_brightness(difference, params)
    mask, regions = _prediction(mask, scores, pair.valid, params)
    regions = classify_directions(regions, pair.before, pair.warped_after, pair.valid, params)

    return Analysis(
        variant=variant,
        detector=detector if pair.registration is not None else None,
        before=pair.before,
        warped_after=pair.warped_after,
        mask=mask,
        valid=pair.valid,
        regions=regions,
        registration=pair.registration,
        low_confidence=pair.low_confidence,
        scale=pair.scale,
        runtime_s=perf_counter() - start,
        params=params,
    )


def _prepare_pair(before, after, detector, params):
    height, width = before.shape[:2]
    scale = max(height, width) / params.working_long_side
    size = (max(1, round(width / scale)), max(1, round(height / scale)))
    working_before = _resize(before, size)
    working_after = _resize(after, size)

    registration = None
    low_confidence = False
    if detector is None:
        warped_after = working_after
        valid = np.ones(working_before.shape[:2], dtype=bool)
        comparison_after = warped_after
    else:
        warped_after, valid, registration, low_confidence = register(
            working_before, working_after, detector, params
        )
        # Fill outside the valid region (coverage eroded by border_erode_px)
        # with Before pixels so warp padding cannot affect blur or morphology.
        comparison_after = np.where(valid[..., None], warped_after, working_before)

    return _PreparedPair(working_before, warped_after, comparison_after, valid, registration,
                         low_confidence, scale)


def _prediction(mask, scores, valid, params):
    mask[~valid] = 0
    return extract_regions(mask, scores, params)


def _brightness_difference(before, after, blur_ksize):
    blur_size = (blur_ksize, blur_ksize)
    gray_before = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), blur_size, 0)
    gray_after = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), blur_size, 0)
    return cv2.absdiff(gray_before, gray_after)


def _threshold_brightness(difference, params):
    mask = (difference > params.diff_threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (params.morph_ksize, params.morph_ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask.astype(bool), difference.astype(np.float32) / 255


def _resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    if image.shape[:2] == (height, width):
        return image
    interpolation = cv2.INTER_AREA if width <= image.shape[1] and height <= image.shape[0] else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interpolation)
