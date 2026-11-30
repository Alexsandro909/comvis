import cv2
import numpy as np

from .params import Params


def compare_robust(
    before: np.ndarray, after: np.ndarray, valid: np.ndarray, params: Params
) -> tuple[np.ndarray, np.ndarray]:
    """Compare an Image Pair whose After has already been filled outside overlap."""
    before_gray = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    after_gray = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    before_lab = cv2.cvtColor(before, cv2.COLOR_BGR2LAB)
    after_lab = cv2.cvtColor(after, cv2.COLOR_BGR2LAB)
    cues = (
        (_gradient(before_gray, params), _gradient(after_gray, params), params.robust_gradient_floor),
        (before_lab[..., 1:].astype(np.float32), after_lab[..., 1:].astype(np.float32), params.robust_chroma_floor),
        (_census(before_gray), _census(after_gray), params.robust_census_floor),
    )
    # A pooled Sobel descriptor needs its blur window plus one Sobel pixel.
    # Census uses a 3x3 window, so the Sobel guard also covers census.
    feature_valid = _interior(valid, params.blur_ksize // 2 + 1)
    morphology_reach = 4 * (params.morph_ksize // 2)
    vote_valid = _interior(feature_valid, params.robust_search_radius + morphology_reach)
    votes = np.zeros(valid.shape, dtype=np.uint8)
    for first, second, floor in cues:
        distance = _neighbourhood_distance(first, second, feature_valid, params.robust_search_radius)
        votes += _cue_vote(distance, vote_valid, floor)

    eligible = vote_valid & ~_shadow_pixels(before, after, params)
    mask = ((votes >= 2) & eligible).astype(np.uint8)
    size = (params.morph_ksize, params.morph_ksize)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, size)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask.astype(bool) & eligible, votes.astype(np.float32) / 3


def _interior(valid: np.ndarray, radius: int) -> np.ndarray:
    size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    return cv2.erode(valid.astype(np.uint8), kernel).astype(bool)


def _gradient(gray: np.ndarray, params: Params) -> np.ndarray:
    # Log luminance makes Sobel derivatives insensitive to multiplicative lighting.
    log_gray = np.log1p(gray.astype(np.float32))
    dx = cv2.Sobel(log_gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(log_gray, cv2.CV_32F, 0, 1)
    size = (params.blur_ksize, params.blur_ksize)
    magnitude = cv2.blur(cv2.magnitude(dx, dy), size)
    # The signed derivatives encode orientation and the pooled magnitude captures texture loss.
    return np.stack((magnitude, dx, dy), axis=-1)


def _census(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape
    padded = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    code = np.zeros_like(gray)
    bit = 1
    for y in range(3):
        for x in range(3):
            if (y, x) == (1, 1):
                continue
            code |= (padded[y:y + height, x:x + width] > gray).astype(np.uint8) * bit
            bit <<= 1
    return code


def _neighbourhood_distance(
    first: np.ndarray, second: np.ndarray, valid: np.ndarray, radius: int
) -> np.ndarray:
    """Take the nearest match in each direction and retain the larger discrepancy."""
    height, width = valid.shape
    forward = np.full(valid.shape, np.inf, dtype=np.float32)
    backward = forward.copy()
    bit_counts = np.array([value.bit_count() for value in range(256)], dtype=np.uint8)
    for dy in range(-min(radius, height - 1), min(radius, height - 1) + 1):
        for dx in range(-min(radius, width - 1), min(radius, width - 1) + 1):
            a = np.s_[max(0, -dy):min(height, height - dy), max(0, -dx):min(width, width - dx)]
            b = np.s_[max(0, dy):min(height, height + dy), max(0, dx):min(width, width + dx)]
            if first.ndim == 2:
                distance = bit_counts[first[a] ^ second[b]]
            else:
                distance = np.abs(first[a] - second[b]).sum(axis=-1)
            comparable = valid[a] & valid[b]
            np.minimum(forward[a], distance, out=forward[a], where=comparable)
            np.minimum(backward[b], distance, out=backward[b], where=comparable)

    return np.where(valid, np.maximum(forward, backward), 0)


def _cue_vote(distance: np.ndarray, valid: np.ndarray, floor: float) -> np.ndarray:
    # Otsu always splits a nonconstant histogram, even when every distance is
    # caused by resampling or quantization. Require a minimum cue distance too.
    samples = distance[valid]
    peak = float(samples.max(initial=0))
    if peak <= floor:
        return np.zeros_like(valid)
    scale = 255 / peak
    samples = np.rint(samples * scale).astype(np.uint8)
    threshold, _ = cv2.threshold(samples, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return valid & (distance > floor) & (np.rint(distance * scale) > threshold)


def _shadow_pixels(before: np.ndarray, after: np.ndarray, params: Params) -> np.ndarray:
    before_hsv = cv2.cvtColor(before, cv2.COLOR_BGR2HSV).astype(np.int16)
    after_hsv = cv2.cvtColor(after, cv2.COLOR_BGR2HSV).astype(np.int16)
    hue_delta = np.abs(before_hsv[..., 0] - after_hsv[..., 0])
    saturation_delta = np.abs(before_hsv[..., 1] - after_hsv[..., 1])
    value_drop = before_hsv[..., 2] - after_hsv[..., 2]
    hue_delta = np.minimum(hue_delta, 180 - hue_delta)
    saturation = np.maximum(before_hsv[..., 1], after_hsv[..., 1])
    # Hue becomes unstable near grayscale.
    similar_hue = (hue_delta <= params.shadow_hue_tolerance) | (
        saturation <= params.shadow_saturation_tolerance
    )
    return (
        similar_hue
        & (saturation_delta <= params.shadow_saturation_tolerance)
        & (value_drop > before_hsv[..., 2] * params.shadow_min_value_drop)
    )
