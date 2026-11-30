from time import perf_counter

import cv2
import numpy as np

from ._direction import classify_directions
from ._regions import extract_regions
from ._registration import register
from ._robust import compare_robust
from .params import Params, load_params
from .types import Analysis, FeatureDetector, SuppressedRegion, TransientObjectDetector, Variant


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

    height, width = before.shape[:2]
    scale = max(height, width) / params.working_long_side
    size = (max(1, round(width / scale)), max(1, round(height / scale)))
    working_before = _resize(before, size)
    working_after = _resize(after, size)

    registration = None
    low_confidence = False
    if variant == Variant.BASELINE:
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

    if variant == Variant.ROBUST:
        mask, scores = compare_robust(working_before, comparison_after, valid, params)
    else:
        mask, scores = _compare_brightness(working_before, comparison_after, params)
    mask[~valid] = 0
    mask, regions = extract_regions(mask, scores, params)
    regions = classify_directions(regions, working_before, warped_after, valid, params)

    suppressed = []
    if variant == Variant.ROBUST and transient_detector is not None:
        boxes = transient_detector.detect(working_before) + transient_detector.detect(warped_after)
        kept = []
        for region in regions:
            x, y, w, h = region.bbox
            best_count, best_box = 0, None
            for box in boxes:
                bx, by, bw, bh = box.bbox
                left, top = max(x, bx), max(y, by)
                right, bottom = min(x + w, bx + bw), min(y + h, by + bh)
                count = int(region.mask[top-y:bottom-y, left-x:right-x].sum()) if right > left and bottom > top else 0
                if count > best_count:
                    best_count, best_box = count, box
            if best_box is not None and best_count / region.area >= params.suppress_overlap:
                suppressed.append(SuppressedRegion(region, best_box.kind))
                mask[y:y+h, x:x+w][region.mask] = False
            else:
                kept.append(region)
        regions = kept

    return Analysis(
        variant=variant,
        detector=detector if registration is not None else None,
        before=working_before,
        warped_after=warped_after,
        mask=mask,
        valid=valid,
        regions=regions,
        suppressed=suppressed,
        registration=registration,
        low_confidence=low_confidence,
        scale=scale,
        runtime_s=perf_counter() - start,
        params=params,
    )


def _compare_brightness(
    before: np.ndarray, after: np.ndarray, params: Params
) -> tuple[np.ndarray, np.ndarray]:
    blur_size = (params.blur_ksize, params.blur_ksize)
    gray_before = cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), blur_size, 0)
    gray_after = cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), blur_size, 0)
    difference = cv2.absdiff(gray_before, gray_after)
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
