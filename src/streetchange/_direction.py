from dataclasses import replace

import cv2
import numpy as np

from .types import Direction


def classify_directions(regions, before, after, params):
    edges_before = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), (5, 5), 0), params.direction_canny_low, params.direction_canny_high)
    edges_after = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), (5, 5), 0), params.direction_canny_low, params.direction_canny_high)
    classified = []
    for region in regions:
        x, y, w, h = region.bbox
        crop = np.s_[y:y + h, x:x + w]
        a = np.count_nonzero(edges_before[crop][region.mask])
        b = np.count_nonzero(edges_after[crop][region.mask])
        if b > a * params.direction_edge_ratio and b - a >= params.direction_min_edge_pixels:
            direction = Direction.APPEARED
        elif a > b * params.direction_edge_ratio and a - b >= params.direction_min_edge_pixels:
            direction = Direction.DISAPPEARED
        else:
            direction = Direction.MODIFIED
        classified.append(replace(region, direction=direction))
    return classified

