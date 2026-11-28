from io import BytesIO

import numpy as np
from PIL import Image

from streetchange import load_photo, map_bbox


def test_load_photo_applies_exif_orientation_and_returns_bgr(tmp_path):
    photo = Image.new("RGB", (2, 1))
    photo.putdata([(255, 0, 0), (0, 0, 255)])
    photo.getexif()[274] = 6
    path = tmp_path / "Before.png"
    photo.save(path, exif=photo.getexif())
    expected = np.array([[[0, 0, 255]], [[255, 0, 0]]], dtype=np.uint8)

    np.testing.assert_array_equal(load_photo(path), expected)
    np.testing.assert_array_equal(load_photo(BytesIO(path.read_bytes())), expected)


def test_map_bbox_maps_working_edges_to_original_pixels():
    assert map_bbox((1, 3, 2, 2), 1.6) == (2, 5, 3, 3)
