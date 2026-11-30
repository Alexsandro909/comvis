"""Run Inspect and Evaluate headlessly from the Streamlit entry point."""

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest

from streetchange import FeatureDetector, Variant


def _check_page(app: AppTest, title: str) -> None:
    if app.exception:
        messages = "\n".join(exception.message for exception in app.exception)
        raise RuntimeError(f"{title} raised an exception:\n{messages}")
    if not any(element.value == title for element in app.title):
        raise RuntimeError(f"{title} did not render")


def _png(photo: Image.Image) -> bytes:
    buffer = BytesIO()
    photo.save(buffer, format="PNG", exif=photo.getexif())
    return buffer.getvalue()


def main() -> None:
    entry = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(str(entry), default_timeout=30).run()
    _check_page(app, "Inspect")

    before = Image.new("RGB", (480, 320), "#333333")
    after = Image.new("RGB", (160, 240), "#333333")
    ImageDraw.Draw(after).rectangle((40, 70, 70, 100), fill="white")
    after.getexif()[274] = 6
    app.file_uploader(key="before_photo").upload("before.png", _png(before), "image/png")
    app.file_uploader(key="after_photo").upload("after.png", _png(after), "image/png")
    app.run()
    _check_page(app, "Inspect")
    variant = next(control for control in app.selectbox if control.label == "Pipeline Variant")
    detector = next(control for control in app.selectbox if control.label == "Feature detector")
    if variant.value != Variant.ROBUST or detector.value != FeatureDetector.SIFT:
        raise RuntimeError("Inspect did not preselect Robust and SIFT.")
    if "Robust" not in variant.options:
        raise RuntimeError("Inspect did not offer the Robust Pipeline Variant.")

    variant.select(Variant.BASELINE)
    app.run()
    _check_page(app, "Inspect")
    images = len(app.image)
    rows = sum(len(table.value) for table in app.dataframe)
    if images != 2 or rows != 1:
        raise RuntimeError(f"Inspect rendered {images} images and {rows} Change Regions.")

    app.switch_page("pages/evaluate.py").run()
    _check_page(app, "Evaluate")
    print("Inspect and Evaluate passed headless smoke checks.")


if __name__ == "__main__":
    main()
