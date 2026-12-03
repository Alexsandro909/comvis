from pathlib import Path
from dataclasses import replace

import cv2
import numpy as np
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from streetchange import Params, Variant, analyze
from tests.synth import paste_square, textured_scene, warp


def test_inspect_displays_original_resolution_preview_and_crops(tmp_path, monkeypatch):
    monkeypatch.setenv("STREETCHANGE_DATA", str(tmp_path))
    monkeypatch.setenv("STREETCHANGE_MODELS", str(tmp_path))
    before = cv2.resize(textured_scene(1024, 768), (2048, 1536), interpolation=cv2.INTER_NEAREST)
    # Add detail that disappears when the photographs are downsampled.
    before[::2, ::2] += 8
    changed = paste_square(before, 800, 600, 120)
    after = warp(changed, np.array([[1., 0., 40.], [0., 1., -24.], [0., 0., 1.]]))
    page = Path(__file__).resolve().parents[1] / "app/pages/inspect.py"
    app = AppTest.from_file(str(page), default_timeout=30).run()
    for key, photo in (("before_photo", before), ("after_photo", after)):
        ok, encoded = cv2.imencode(".png", photo)
        assert ok
        app.file_uploader(key=key).upload(f"{key}.png", encoded.tobytes(), "image/png")
    app.run()
    assert not app.exception

    displayed = []
    display_image = DeltaGenerator.image

    def record_image(self, image, *args, **kwargs):
        displayed.append((kwargs.get("caption"), image))
        return display_image(self, image, *args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "image", record_image)
    app.selectbox[0].select(Variant.PLAIN).run()
    assert not app.exception
    assert not app.warning
    assert displayed[0][0] == "Before"
    np.testing.assert_array_equal(displayed[0][1], before)
    assert len(app.dataframe[0].value) == 1
    bounds = app.dataframe[0].value["Bounding box (x, y, w, h)"].iat[0]
    x, y, w, h = map(int, bounds.strip("()").split(","))
    assert displayed[-2][0] == "Before"
    np.testing.assert_array_equal(displayed[-2][1], before[y:y + h, x:x + w])
    assert displayed[-1][0] == "Warped After"
    assert displayed[-1][1].shape == (h, w, 3)
    np.testing.assert_array_equal(displayed[-1][1][h // 2, w // 2], [230, 230, 230])


def test_inspect_hides_low_confidence_regions_until_requested(tmp_path, monkeypatch):
    monkeypatch.setenv("STREETCHANGE_DATA", str(tmp_path))
    monkeypatch.setenv("STREETCHANGE_MODELS", str(tmp_path))
    before = np.full((120, 160, 3), 40, np.uint8)
    after = paste_square(before, 50, 40, 30)
    result = analyze(before, after, variant=Variant.PLAIN, params=Params(working_long_side=160))
    assert result.regions and result.low_confidence
    monkeypatch.setattr("streetchange.analyze", lambda *args, **kwargs: result)
    page = Path(__file__).resolve().parents[1] / "app/pages/inspect.py"
    app = AppTest.from_file(str(page), default_timeout=30).run()
    for key, photo in (("before_photo", before), ("after_photo", after)):
        ok, encoded = cv2.imencode(".png", photo)
        assert ok
        app.file_uploader(key=key).upload(f"{key}.png", encoded.tobytes(), "image/png")
    app.run()
    assert not app.exception
    assert "could not be aligned" in app.warning[0].value
    assert not app.dataframe
    assert len(app.image) == 4
    next(toggle for toggle in app.toggle if toggle.label == "Show Change Regions anyway").set_value(True).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 1
    assert len(app.image) == 6
    result.registration = replace(result.registration, inlier_count=5)
    app.run()
    assert "too weak" in app.warning[0].value
