import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_geometric_page_shows_provenance_and_hides_unidentified_results(tmp_path, monkeypatch):
    monkeypatch.setenv("STREETCHANGE_RESULTS", str(tmp_path))
    directory = tmp_path / "synthetic"
    directory.mkdir()
    (directory / "geometric.csv").write_text(
        "detector,kind,magnitude,pair_id,corner_error_px,success,runtime_s\n"
        "sift,translation,0,example,0,True,1\n", encoding="utf-8")
    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app/pages/evaluate.py"), default_timeout=30).run()
    assert any("No saved geometric" in item.value for item in page.info)
    (directory / "geometric.json").write_text(json.dumps({"created": "2026-01-01", "datasets": {"vlcmucd": 20}}))
    page.run()
    assert not page.exception
    assert any("2026-01-01" in item.value and "20" in item.value and "dev Image Pairs" in item.value
               for item in page.caption)
