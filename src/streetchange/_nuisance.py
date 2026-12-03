"""Classical colour and texture masks for Nuisance shared by both photographs."""

import cv2
import numpy as np


def sky_mask(image: np.ndarray) -> np.ndarray:
    """Return smooth bright or blue sky connected to the top row, as a bool mask."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gradient = cv2.blur(cv2.magnitude(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    ), (9, 9))
    hue, saturation, value = cv2.split(hsv)
    candidate = (
        ((value > 120) & (saturation < 70))
        | ((hue > 90) & (hue < 130) & (value > 100))
    ) & (gradient < 40)
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, labels = cv2.connectedComponents(candidate)
    top_labels = np.unique(labels[0])
    mask = np.isin(labels, top_labels[top_labels != 0])
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(bool)


def vegetation_mask(image: np.ndarray) -> np.ndarray:
    """Return an excess-green vegetation mask as bool pixels."""
    colour = image.astype(np.float32) + 1
    blue, green, red = cv2.split(colour / colour.sum(-1, keepdims=True))
    mask = ((2 * green - red - blue) > 0.06).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
