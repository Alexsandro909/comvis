from io import BytesIO

import numpy as np
import pytest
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


def test_load_photo_reports_when_pillow_rejects_the_pixel_count(monkeypatch):
    buffer = BytesIO()
    Image.new("RGB", (3, 3)).save(buffer, format="PNG")
    buffer.seek(0)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 4)

    with pytest.raises(ValueError, match="Photograph exceeds the permitted pixel count"):
        load_photo(buffer)


def test_map_bbox_maps_working_edges_to_original_pixels():
    assert map_bbox((1, 3, 2, 2), 1.6) == (2, 5, 3, 3)


def test_map_bbox_clips_working_resolution_rounding_at_the_original_edge():
    assert map_bbox((0, 0, 1024, 683), 4, original_size=(4096, 2731)) == (0, 0, 4096, 2731)
