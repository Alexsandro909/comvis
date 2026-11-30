from dataclasses import replace

import cv2
import numpy as np

from .params import Params
from .types import ChangeRegion, Direction


def classify_directions(
    regions: list[ChangeRegion],
    before: np.ndarray,
    after: np.ndarray,
    valid: np.ndarray,
    params: Params,
) -> list[ChangeRegion]:
    if not regions:
        return regions

    edges_before = _edges(before, params)
    edges_after = _edges(after, params)
    # Gaussian blur, the Canny gradient, and non-maximum suppression
    # can read across an invalid boundary. The image frame is valid.
    ring = params.direction_ring_px
    ring_kernel = np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)
    radius = params.direction_blur_ksize // 2 + ring + 2
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    safe = cv2.erode(
        valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1
    ).astype(bool)

    height, width = valid.shape
    classified = []
    for region in regions:
        x, y, box_width, box_height = region.bbox
        left, top = max(0, x - ring), max(0, y - ring)
        right, bottom = min(width, x + box_width + ring), min(height, y + box_height + ring)
        crop = np.s_[top:bottom, left:right]
        local_mask = np.zeros((bottom - top, right - left), dtype=np.uint8)
        local_mask[y - top:y - top + box_height, x - left:x - left + box_width] = region.mask
        sample = cv2.dilate(local_mask, ring_kernel).astype(bool) & safe[crop]

        direction = Direction.MODIFIED
        if np.count_nonzero(sample) >= max(1, params.direction_min_pixels):
            before_density = np.mean(edges_before[crop][sample])
            after_density = np.mean(edges_after[crop][sample])
            if _less_structure(before_density, after_density, params):
                direction = Direction.APPEARED
            elif _less_structure(after_density, before_density, params):
                direction = Direction.DISAPPEARED

        classified.append(replace(region, direction=direction))
    return classified


def _less_structure(first: float, second: float, params: Params) -> bool:
    return first < params.direction_floor <= second or first < params.direction_ratio * second


def _edges(image: np.ndarray, params: Params) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel_size = params.direction_blur_ksize
    smoothed = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    return cv2.Canny(smoothed, params.direction_canny_low, params.direction_canny_high) != 0
