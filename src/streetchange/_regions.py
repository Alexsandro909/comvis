import cv2
import numpy as np

from .params import Params
from .types import ChangeRegion


def extract_regions(
    mask: np.ndarray, scores: np.ndarray, params: Params
) -> tuple[np.ndarray, list[ChangeRegion]]:
    """Return the retained mask and ranked regions from valid pixels and scores in [0, 1]."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    retained = np.zeros(mask.shape, dtype=bool)
    regions = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        if area < params.min_region_area or min(width, height) < 3:
            continue
        crop = np.s_[y:y + height, x:x + width]
        region_mask = labels[crop] == label
        retained[crop] |= region_mask
        regions.append(ChangeRegion(
            bbox=(x, y, width, height),
            area=area,
            score=float(scores[crop][region_mask].mean()),
            mask=region_mask,
        ))
    regions.sort(key=lambda region: region.score, reverse=True)
    return retained, regions
