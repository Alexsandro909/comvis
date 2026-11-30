from dataclasses import replace

import cv2
import numpy as np

from .types import Direction


def classify_directions(regions, before, after, valid, params):
    edges_before = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (params.direction_blur_ksize, params.direction_blur_ksize), 0), params.direction_canny_low, params.direction_canny_high)
    edges_after = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (params.direction_blur_ksize, params.direction_blur_ksize), 0), params.direction_canny_low, params.direction_canny_high)
    radius = params.direction_blur_ksize // 2 + 2
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    safe = cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    classified = []
    for region in regions:
        x, y, w, h = region.bbox
        crop = np.s_[y:y + h, x:x + w]
        sample = region.mask & safe[crop]
        n = np.count_nonzero(sample)
        a = np.count_nonzero(edges_before[crop][sample])
        b = np.count_nonzero(edges_after[crop][sample])
        if n and a / n < params.direction_structure_floor and b / n >= params.direction_structure_floor and b > a * params.direction_edge_ratio and b - a >= params.direction_min_edge_pixels:
            direction = Direction.APPEARED
        elif n and b / n < params.direction_structure_floor and a / n >= params.direction_structure_floor and a > b * params.direction_edge_ratio and a - b >= params.direction_min_edge_pixels:
            direction = Direction.DISAPPEARED
        else:
            direction = Direction.MODIFIED
        classified.append(replace(region, direction=direction))
    return classified



