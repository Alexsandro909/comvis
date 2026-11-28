"""Deterministic synthetic Image Pairs for tests without datasets."""

import cv2
import numpy as np


def textured_scene(width: int = 640, height: int = 480, *, seed: int = 0) -> np.ndarray:
    """Return a BGR scene with fine texture and distinct features."""
    rng = np.random.default_rng(seed)
    image = rng.integers(30, 106, (height, width, 3), dtype=np.uint8)
    for _ in range(100):
        center = tuple(map(int, rng.integers((0, 0), (width, height))))
        color = tuple(map(int, rng.integers(10, 110, 3)))
        cv2.circle(image, center, int(rng.integers(3, 20)), color, -1)
    return image


def paste_square(
    image: np.ndarray, x: int, y: int, side: int, color: tuple[int, int, int] = (230, 230, 230)
) -> np.ndarray:
    after = image.copy()
    after[y:y + side, x:x + side] = color
    return after
