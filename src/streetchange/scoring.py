import cv2
import numpy as np

from .types import Analysis, Scores


def score(prediction, gt, valid, *, regions=None, gt_instances=None):
    if isinstance(prediction, Analysis):
        regions = prediction.regions
        valid = np.asarray(valid, bool) & prediction.valid
        prediction = prediction.mask
    pred = np.asarray(prediction, bool)
    gt = np.asarray(gt, bool)
    valid = np.asarray(valid, bool)
    if pred.shape != gt.shape or pred.shape != valid.shape:
        raise ValueError('mask shapes must match')
    tp = int(np.count_nonzero(pred & gt & valid))
    fp = int(np.count_nonzero(pred & ~gt & valid))
    fn = int(np.count_nonzero(~pred & gt & valid))
    p = tp / (tp + fp) if tp + fp else float(fn == 0)
    r = tp / (tp + fn) if tp + fn else float(fp == 0)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    if regions is None:
        raise ValueError('regions are required for mask predictions')
    covered = np.zeros(pred.shape, bool)
    false_alarms = 0
    for region in regions:
        x, y, w, h = region.bbox
        part = np.asarray(region.mask, bool) & valid[y:y+h, x:x+w]
        covered[y:y+h, x:x+w] |= part
        false_alarms += not np.any(part & gt[y:y+h, x:x+w])
    if gt_instances is None:
        _, labels = cv2.connectedComponents(gt.astype(np.uint8), connectivity=8)
    else:
        labels = np.asarray(gt_instances)
        if labels.shape != pred.shape:
            raise ValueError('instance shape must match')
    ids = np.unique(labels[gt & valid])
    ids = ids[ids != 0]
    hits = sum(np.any((labels == label) & gt & valid & covered) for label in ids)
    return Scores(p, r, f1, iou, tp, fp, fn, hits / len(ids) if len(ids) else None, int(false_alarms))


def corner_error(h_est, h_true, size, *, threshold_px=5.0):
    w, h = size
    corners = np.array([[[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]], dtype=np.float64)
    est = cv2.perspectiveTransform(corners, np.asarray(h_est, dtype=np.float64))
    true = cv2.perspectiveTransform(corners, np.asarray(h_true, dtype=np.float64))
    error = float(np.linalg.norm(est - true, axis=2).mean())
    return error, error <= threshold_px
