"""Run Inspect and Evaluate headlessly from the Streamlit entry point."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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
    if images != 4 or rows != 1:
        raise RuntimeError(f"Inspect rendered {images} images and {rows} Change Regions.")

    with TemporaryDirectory() as results, patch.dict("os.environ", {"STREETCHANGE_RESULTS": results}):
        app.switch_page("pages/evaluate.py").run()
        _check_page(app, "Evaluate")
        if not any("No saved evaluation results" in item.value for item in app.info):
            raise RuntimeError("Evaluate did not show its empty state.")

        directory = Path(results) / "eval"
        directory.mkdir()
        (directory / "summary.csv").write_text(
            "dataset,variant,detector,precision,recall,f1,iou,hit_rate,false_alarms_per_pair,"
            "mean_runtime_s,low_confidence_rate,n_pairs,params_id\n"
            "vlcmucd,baseline,none,0.5,1,0.6667,0.5,1,2,0.125,0,1,01234567\n"
            "pscd,plain,sift,1,1,1,1,,0,0.25,0,1,89abcdef\n",
            encoding="utf-8",
        )
        app.run()
        _check_page(app, "Evaluate")
        if not any("counts vehicles as changes" in item.value for item in app.caption):
            raise RuntimeError("Evaluate did not show the VL-CMU-CD caveat.")
        if len(app.dataframe) != 2:
            raise RuntimeError("Evaluate did not show a table per dataset.")
        runtimes = [table.value["Mean runtime (s)"].iat[0] for table in app.dataframe]
        if sorted(runtimes) != [0.125, 0.25]:
            raise RuntimeError("Evaluate did not show the saved mean runtimes.")

        partial = directory.with_name("eval-partial")
        partial.mkdir()
        (partial / "summary.csv").write_bytes((directory / "summary.csv").read_bytes())
        (partial / "run.json").write_text(
            '{"limit": 1, "dataset_filter": "vlcmucd"}', encoding="utf-8"
        )
        app.run()
        _check_page(app, "Evaluate")
        if app.warning:
            raise RuntimeError("Evaluate warned about a partial run while showing the full run.")
        if not app.selectbox:
            raise RuntimeError("Evaluate did not let the user select the saved partial run.")
        app.selectbox[0].select("Partial evaluation").run()
        _check_page(app, "Evaluate")
        if not any(
            item.value == "Partial run: 1 Image Pair per dataset, VL-CMU-CD only"
            for item in app.warning
        ):
            raise RuntimeError("Evaluate did not show the saved partial run scope.")
    print("Inspect and Evaluate passed headless smoke checks.")


if __name__ == "__main__":
    main()

