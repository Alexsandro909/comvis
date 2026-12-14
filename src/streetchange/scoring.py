"""Pixel, Change Region, and Registration scores."""

import cv2
import numpy as np

from .types import Analysis, ChangeRegion, Scores


def score(
    prediction: Analysis | np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    *,
    regions: list[ChangeRegion] | None = None,
    gt_instances: np.ndarray | None = None,
) -> Scores:
    """Score an Image Pair in working Before coordinates."""
    analysis = prediction if isinstance(prediction, Analysis) else None
    pred = np.asarray(analysis.mask if analysis is not None else prediction, bool)
    gt = np.asarray(gt, bool)
    valid = np.asarray(valid, bool)
    if pred.ndim != 2 or pred.shape != gt.shape or pred.shape != valid.shape:
        raise ValueError("2D mask shapes must match")
    if analysis is not None:
        if analysis.valid.shape != pred.shape:
            raise ValueError("Analysis valid mask shape must match")
        valid = valid & analysis.valid
        regions = analysis.regions
    if regions is None:
        raise ValueError("regions are required for mask predictions")
    p, r, f1, iou, tp, fp, fn = _pixel_scores(pred, gt, valid)
    covered = np.zeros(pred.shape, bool)
    false_alarms = 0
    for region in regions:
        x, y, w, h = region.bbox
        box = np.s_[y : y + h, x : x + w]
        part = np.asarray(region.mask, bool)
        covered[box] |= part
        false_alarms += int(not np.any(part & gt[box]))
    if gt_instances is None:
        _, labels = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
    else:
        labels = np.asarray(gt_instances)
        if labels.shape != pred.shape:
            raise ValueError("instance shape must match")
    annotated = gt & valid & (labels != 0)
    instances = np.unique(labels[annotated]).size
    hits = np.unique(labels[annotated & covered]).size
    return Scores(p, r, f1, iou, tp, fp, fn, hits / instances if instances else None, false_alarms)


def _pixel_scores(pred, gt, valid):
    tp = int(np.count_nonzero(pred & gt & valid))
    fp = int(np.count_nonzero(pred & ~gt & valid))
    fn = int(np.count_nonzero(~pred & gt & valid))
    p = tp / (tp + fp) if tp + fp else float(fn == 0)
    r = tp / (tp + fn) if tp + fn else float(fp == 0)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    return p, r, f1, iou, tp, fp, fn


def corner_error(
    h_est: np.ndarray,
    h_true: np.ndarray,
    size: tuple[int, int],
    *,
    threshold_px: float = 5.0,
) -> tuple[float, bool]:
    """Compare the mean displacement of the four projected After corners."""
    w, h = size
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]])
    est = corners @ np.asarray(h_est, dtype=np.float64).T
    true = corners @ np.asarray(h_true, dtype=np.float64).T
    if not np.all(np.isfinite([est, true])) or np.any(est[:, 2] == 0) or np.any(true[:, 2] == 0):
        return float("inf"), False
    delta = est[:, :2] / est[:, 2:] - true[:, :2] / true[:, 2:]
    error = float(np.linalg.norm(delta, axis=1).mean())
    return error, error <= threshold_px
