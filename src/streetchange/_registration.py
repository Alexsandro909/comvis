import cv2
import numpy as np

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
        before_points, before_desc = extractor.detectAndCompute(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), None)
        after_points, after_desc = extractor.detectAndCompute(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), None)
        if before_desc is None or after_desc is None or len(before_desc) < 2:
            return None

        neighbors = cv2.BFMatcher(norm).knnMatch(after_desc, before_desc, k=2)
        matches = [
            pair[0] for pair in neighbors
            if len(pair) == 2 and pair[0].distance < params.ratio_test * pair[1].distance
        ]
        if len(matches) < 4:
            return None

        source = np.float32([after_points[match.queryIdx].pt for match in matches])
        target = np.float32([before_points[match.trainIdx].pt for match in matches])
        homography, inliers = cv2.findHomography(source, target, cv2.RANSAC, params.ransac_threshold_px)
    except cv2.error:
        return None

    if homography is None or inliers is None or not np.isfinite(homography).all():
        return None
    inlier_count = int(np.count_nonzero(inliers))
    if inlier_count < 4 or np.linalg.matrix_rank(homography) < 3:
        return None
    return homography, inlier_count, inlier_count / len(matches)
