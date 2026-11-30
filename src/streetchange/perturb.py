"""Synthetic Nuisances applied to an After photograph."""
import cv2
import numpy as np


def photometric(image, kind, strength, seed=0):
    """Apply a Nuisance: brightness +/-60, gamma 0.5 to 2, or a soft shadow.

    Brightness sign and gamma direction alternate by seed. Shadow darkens a
    seeded soft-edged polygon by up to 60 percent in HSV value.
    """
    if kind not in ('brightness', 'gamma', 'shadow') or not 0 <= strength <= 1:
        raise ValueError('Unknown kind or strength outside [0, 1]')
    if strength == 0:
        return image.copy()
    if kind == 'brightness':
        offset = 60 * strength * (1 if seed % 2 == 0 else -1)
        return np.clip(image.astype(np.float32) + offset, 0, 255).astype(image.dtype)
    if kind == 'gamma':
        gamma = 2 ** (strength * (1 if seed % 2 == 0 else -1))
        return np.clip(255 * (image.astype(np.float32) / 255) ** gamma, 0, 255).astype(image.dtype)
    height, width = image.shape[:2]
    rng = np.random.default_rng(seed)
    shift = rng.uniform(-0.1, 0.1)
    points = np.array([[(0, 0), (int(width * (0.65 + shift)), 0),
                        (int(width * (0.35 + shift)), height - 1), (0, height - 1)]], np.int32)
    mask = np.zeros((height, width), np.float32)
    cv2.fillPoly(mask, points, 1)
    sigma = max(1, min(height, width) * 0.04)
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = (hsv[:, :, 2].astype(np.float32) * (1 - 0.6 * strength * mask)).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
