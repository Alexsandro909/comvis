import cv2
import numpy as np

from ._nuisance import sky_mask
from .params import Params
from .types import FeatureDetector, RegistrationQuality


def register(
    before: np.ndarray, after: np.ndarray, detector: FeatureDetector, params: Params,
    *, homography: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, RegistrationQuality, bool]:
    """Return the warped After, valid region, Registration quality and Low Confidence."""
    fixed = homography is not None
    if fixed:
        homography = np.asarray(homography, dtype=np.float64)
        if homography.shape != (3, 3) or not np.isfinite(homography).all():
            raise ValueError("homography must be a finite 3x3 matrix")
        estimate = homography, 0, 0.0
    else:
        estimate = _estimate_homography(before, after, detector, params)
        if estimate is not None and not _plausible_homography(estimate[0], after.shape[:2], params):
            estimate = None
        if estimate is not None:
            estimate = (estimate[0] / estimate[0][2, 2], estimate[1], estimate[2])
    height, width = before.shape[:2]
    if estimate is None:
        homography, inlier_count, inlier_ratio = np.eye(3), 0, 0.0
        warped_after = after
        coverage = np.ones((height, width), dtype=np.uint8)
    else:
        homography, inlier_count, inlier_ratio = estimate
        warped_after = cv2.warpPerspective(after, homography, (width, height))
        # Match the photograph's interpolation and exclude partially covered pixels.
        footprint = np.ones(after.shape[:2], dtype=np.float32)
        coverage = (cv2.warpPerspective(footprint, homography, (width, height)) == 1).astype(np.uint8)

    overlap = float(coverage.mean())
    radius = params.border_erode_px
    if radius > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1, 2 * radius + 1))
        coverage = cv2.erode(coverage, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    quality = RegistrationQuality(inlier_count, inlier_ratio, overlap, homography)
    low_confidence = overlap < params.min_overlap or (
        not fixed and (estimate is None or inlier_count < params.min_inliers)
    )
    return warped_after, coverage.astype(bool), quality, low_confidence


def _estimate_homography(
    before: np.ndarray, after: np.ndarray, detector: FeatureDetector, params: Params
) -> tuple[np.ndarray, int, float] | None:
    if detector == FeatureDetector.SIFT:
        extractor = cv2.SIFT_create(nfeatures=params.max_features)
        norm = cv2.NORM_L2
    elif detector == FeatureDetector.ORB:
        extractor = cv2.ORB_create(nfeatures=params.max_features)
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError(f"Unknown feature detector: {detector}")

    try:
        before_points, before_desc = extractor.detectAndCompute(
            cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), _detection_mask(before, params)
        )
        after_points, after_desc = extractor.detectAndCompute(
            cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), _detection_mask(after, params)
        )
        if before_desc is None or after_desc is None or len(before_desc) < 2:
            return None

        if detector == FeatureDetector.SIFT:
            before_desc = np.sqrt(before_desc / (before_desc.sum(1, keepdims=True) + 1e-7)).astype(np.float32)
            after_desc = np.sqrt(after_desc / (after_desc.sum(1, keepdims=True) + 1e-7)).astype(np.float32)
        neighbors = cv2.BFMatcher(norm).knnMatch(after_desc, before_desc, k=2)
        matches = [
            pair[0] for pair in neighbors
            if len(pair) == 2 and pair[0].distance < params.ratio_test * pair[1].distance
        ]
        if len(matches) < 4:
            return None

        source = np.float32([after_points[match.queryIdx].pt for match in matches])
        target = np.float32([before_points[match.trainIdx].pt for match in matches])
        homography, inliers = cv2.findHomography(
            source, target, cv2.USAC_MAGSAC, params.ransac_threshold_px,
            maxIters=10000, confidence=0.999,
        )
    except cv2.error:
        return None

    if homography is None or inliers is None or not np.isfinite(homography).all():
        return None
    inlier_count = int(np.count_nonzero(inliers))
    if inlier_count < 4 or np.linalg.matrix_rank(homography) < 3:
        return None
    return homography, inlier_count, inlier_count / len(matches)


def _detection_mask(image: np.ndarray, params: Params) -> np.ndarray | None:
    if not params.registration_sky_mask:
        return None
    mask = ~sky_mask(image)
    return mask.astype(np.uint8) * 255 if mask.mean() >= 0.05 else None


def _plausible_homography(homography: np.ndarray, shape: tuple[int, int], params: Params) -> bool:
    """Check estimated After-to-Before geometry before using it for Registration."""
    if not np.isfinite(homography).all() or np.isclose(homography[2, 2], 0):
        return False
    homography = homography / homography[2, 2]
    height, width = shape
    if (abs(homography[2, 0]) * width > params.max_warp_perspective
            or abs(homography[2, 1]) * height > params.max_warp_perspective):
        return False
    corners = np.float32([[[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]])
    quad = cv2.perspectiveTransform(corners, homography)
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad):
        return False
    area_ratio = cv2.contourArea(quad) / (width * height)
    return params.min_warp_area_ratio <= area_ratio <= 1 / params.min_warp_area_ratio
