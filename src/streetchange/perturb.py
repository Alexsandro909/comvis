"""Synthetic perturbations of Views."""

import cv2
import numpy as np


def geometric(image, kind, magnitude, seed=0):
    """Perturb a View; return its After and After-to-Before homography.

    Translation is horizontal; rotation and scale are about the image centre.
    Scale magnitude is a positive factor, with 1 representing identity.
    """
    height, width = image.shape[:2]
    if kind == "translation":
        forward = np.array([[1., 0., magnitude], [0., 1., 0.], [0., 0., 1.]])
    elif kind in ("rotation", "scale"):
        if kind == "scale" and magnitude <= 0:
            raise ValueError("Scale factor must be positive")
        affine = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2),
                                         magnitude if kind == "rotation" else 0,
                                         magnitude if kind == "scale" else 1)
        forward = np.vstack((affine, [0., 0., 1.]))
    else:
        raise ValueError(f"Unsupported geometric perturbation: {kind}")
    h_true = np.linalg.inv(forward)
    after = cv2.warpPerspective(image, forward, (width, height))
    return after, h_true
