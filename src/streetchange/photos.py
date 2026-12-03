from os import PathLike
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps


def load_photo(file_or_path: str | PathLike[str] | BinaryIO) -> np.ndarray:
    """Decode a photograph to BGR after applying its EXIF orientation."""
    try:
        with Image.open(file_or_path) as photo:
            rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
    except Image.DecompressionBombError as error:
        raise ValueError("Photograph exceeds the permitted pixel count.") from error
    return rgb[:, :, ::-1].copy()


def map_bbox(
    bbox: tuple[int, int, int, int],
    scale: float,
    original_size: tuple[int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Map a working Before box and optionally clip to the original (width, height)."""
    x, y, width, height = bbox
    left = round(x * scale)
    top = round(y * scale)
    right = round((x + width) * scale)
    bottom = round((y + height) * scale)
    if original_size is not None:
        original_width, original_height = original_size
        left = min(max(left, 0), original_width)
        top = min(max(top, 0), original_height)
        right = min(max(right, 0), original_width)
        bottom = min(max(bottom, 0), original_height)
    return left, top, right - left, bottom - top
