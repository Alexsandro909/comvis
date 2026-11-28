from os import PathLike
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps


def load_photo(file_or_path: str | PathLike[str] | BinaryIO) -> np.ndarray:
    """Decode a photograph to BGR after applying its EXIF orientation."""
    with Image.open(file_or_path) as photo:
        rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
    return rgb[:, :, ::-1].copy()


def map_bbox(bbox: tuple[int, int, int, int], scale: float) -> tuple[int, int, int, int]:
    """Map a working Before box to the original Before coordinates."""
    x, y, width, height = bbox
    left = round(x * scale)
    top = round(y * scale)
    right = round((x + width) * scale)
    bottom = round((y + height) * scale)
    return left, top, right - left, bottom - top
