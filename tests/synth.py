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


def warp(before: np.ndarray, h_true: np.ndarray) -> np.ndarray:
    """Make an After from a known After-to-Before homography."""
    height, width = before.shape[:2]
    return cv2.warpPerspective(
        before, h_true, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )


def shadow(
    image: np.ndarray, polygon: list[tuple[int, int]], *, strength: float = 0.4
) -> np.ndarray:
    """Darken the pixels inside a polygon by the given fraction."""
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 1)
    affected = mask != 0
    after = image.copy()
    after[affected] = np.rint(after[affected] * (1 - strength)).astype(np.uint8)
    return after


def adjust_brightness(image: np.ndarray, *, offset: int) -> np.ndarray:
    return np.clip(image.astype(np.int16) + offset, 0, 255).astype(np.uint8)


def adjust_gamma(image: np.ndarray, *, gamma: float) -> np.ndarray:
    return np.rint(255 * (image / 255) ** gamma).astype(np.uint8)
