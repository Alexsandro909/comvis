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
    radius = params.direction_blur_ksize // 2 + 2
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    safe = cv2.erode(
        valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1
    ).astype(bool)

    classified = []
    for region in regions:
        x, y, width, height = region.bbox
        crop = np.s_[y:y + height, x:x + width]
        sample = region.mask & safe[crop]
        sample_size = np.count_nonzero(sample)
        before_count = np.count_nonzero(edges_before[crop][sample])
        after_count = np.count_nonzero(edges_after[crop][sample])

        direction = Direction.MODIFIED
        if sample_size and abs(after_count - before_count) >= params.direction_min_edge_pixels:
            before_density = before_count / sample_size
            after_density = after_count / sample_size
            if max(before_density, after_density) >= params.direction_structure_floor:
                if after_density > params.direction_edge_ratio * before_density:
                    direction = Direction.APPEARED
                elif before_density > params.direction_edge_ratio * after_density:
                    direction = Direction.DISAPPEARED

        classified.append(replace(region, direction=direction))
    return classified


def _edges(image: np.ndarray, params: Params) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel_size = params.direction_blur_ksize
    smoothed = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    return cv2.Canny(smoothed, params.direction_canny_low, params.direction_canny_high)
