"""Synthetic perturbations of Views."""

import cv2
import numpy as np


def photometric(image: np.ndarray, kind: str, strength: float, seed: int = 0) -> np.ndarray:
    """Return an After with a photometric Nuisance at a strength in [0, 1].

    Brightness adds 60 * strength levels and clips to [0, 255]. Gamma raises
    normalized channel values to 2 ** strength. Odd seeds negate the offset
    or invert the exponent, so the full-strength gamma is 2 or 0.5.
    Shadow blurs the edges of a seeded polygon and multiplies HSV value by
    (1 - 0.6 * strength * coverage) at each pixel. Zero strength returns a copy.
    """
    if kind not in ("brightness", "gamma", "shadow"):
        raise ValueError(f"Unknown photometric kind: {kind}")
    if not 0 <= strength <= 1:
        raise ValueError("Photometric strength must be in [0, 1]")
    if strength == 0:
        return image.copy()
    if kind == "brightness":
        offset = 60 * strength * (1 if seed % 2 == 0 else -1)
        return np.clip(image.astype(np.float32) + offset, 0, 255).astype(image.dtype)
    if kind == "gamma":
        gamma = 2 ** (strength * (1 if seed % 2 == 0 else -1))
        return np.clip(255 * (image.astype(np.float32) / 255) ** gamma, 0, 255).astype(image.dtype)
    height, width = image.shape[:2]
    rng = np.random.default_rng(seed)
    shift = rng.uniform(-0.1, 0.1)
    points = np.array([
        (0, 0), (int(width * (0.65 + shift)), 0),
        (int(width * (0.35 + shift)), height - 1), (0, height - 1),
    ], dtype=np.int32)
    mask = np.zeros((height, width), np.float32)
    cv2.fillPoly(mask, [points], 1)
    sigma = max(1, min(height, width) * 0.04)
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    affected = mask > 0
    after = image.copy()
    factor = 1 - 0.6 * strength * mask[affected, None]
    after[affected] = np.rint(image[affected].astype(np.float32) * factor).astype(image.dtype)
    return after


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
