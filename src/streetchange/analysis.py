from time import perf_counter

import cv2
import numpy as np

from .params import Params, load_params
from .types import Analysis, ChangeRegion, FeatureDetector, TransientObjectDetector, Variant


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
    if variant != Variant.BASELINE:
        raise NotImplementedError(f"The {variant} Pipeline Variant is not implemented yet.")
    if params is None:
        params = load_params(variant)

    height, width = before.shape[:2]
    scale = max(height, width) / params.working_long_side
    size = (max(1, round(width / scale)), max(1, round(height / scale)))
    working_before = _resize(before, size)
    working_after = _resize(after, size)

    blur_size = (params.blur_ksize, params.blur_ksize)
    gray_before = cv2.GaussianBlur(cv2.cvtColor(working_before, cv2.COLOR_BGR2GRAY), blur_size, 0)
    gray_after = cv2.GaussianBlur(cv2.cvtColor(working_after, cv2.COLOR_BGR2GRAY), blur_size, 0)
    difference = cv2.absdiff(gray_before, gray_after)
    mask = (difference > params.diff_threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (params.morph_ksize, params.morph_ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        crop = np.s_[y:y + height, x:x + width]
        region_mask = labels[crop] == label
        regions.append(ChangeRegion(
            bbox=(x, y, width, height),
            area=area,
            score=float(difference[crop][region_mask].mean() / 255),
            mask=region_mask,
        ))
    regions.sort(key=lambda region: region.score, reverse=True)

    return Analysis(
        variant=Variant.BASELINE,
        detector=None,
        before=working_before,
        warped_after=working_after,
        mask=mask.astype(bool),
        valid=np.ones(mask.shape, dtype=bool),
        regions=regions,
        low_confidence=False,
        scale=scale,
        runtime_s=perf_counter() - start,
        params=params,
    )


def _resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    width, height = size
    if image.shape[:2] == (height, width):
        return image
    interpolation = cv2.INTER_AREA if width <= image.shape[1] and height <= image.shape[0] else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interpolation)
