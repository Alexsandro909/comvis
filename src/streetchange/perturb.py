"""Synthetic perturbations of Views."""

import cv2
import numpy as np


def geometric(image, kind, magnitude, seed=0):
    """Translate an image and return the After-to-Before homography."""
    if kind != "translation":
        raise ValueError(f"Unsupported geometric perturbation: {kind}")
    h_true = np.array([[1., 0., -magnitude], [0., 1., 0.], [0., 0., 1.]])
    height, width = image.shape[:2]
    after = cv2.warpPerspective(image, h_true, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return after, h_true
