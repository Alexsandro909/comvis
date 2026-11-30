import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def test_geometric_page_shows_provenance_and_hides_unidentified_results(tmp_path, monkeypatch):
    monkeypatch.setenv("STREETCHANGE_RESULTS", str(tmp_path))
    directory = tmp_path / "synthetic"
    directory.mkdir()
    evaluation = tmp_path / "eval"
    evaluation.mkdir()
    (evaluation / "summary.csv").write_text(
        "dataset,variant,detector,precision,recall,f1,iou,hit_rate,false_alarms_per_pair,"
        "mean_runtime_s,low_confidence_rate,n_pairs,params_id\n", encoding="utf-8")
    manifest = evaluation / "run.json"
    manifest.write_text(json.dumps({"created": "2026-01-02"}), encoding="utf-8")
    (directory / "geometric.csv").write_text(
        "detector,kind,magnitude,pair_id,corner_error_px,success,runtime_s\n"
        "sift,translation,0,example,0,True,1\n", encoding="utf-8")
    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app/pages/evaluate.py"), default_timeout=30).run()
    assert any("No saved geometric" in item.value for item in page.info)
    (directory / "geometric.json").write_text(json.dumps({"created": "2026-01-01", "datasets": {"vlcmucd": 20}}))
    page.run()
    assert not page.exception
    assert any("No saved geometric" in item.value for item in page.info)
    assert not page.get("plotly_chart")
    manifest.write_text(json.dumps({"created": "2026-01-01"}), encoding="utf-8")
    page.run()
    assert not page.exception
    assert any("2026-01-01" in item.value and "20" in item.value and "dev Image Pairs" in item.value
               for item in page.caption)

def test_geometric_page_hides_results_without_a_selected_run(tmp_path, monkeypatch):
    monkeypatch.setenv("STREETCHANGE_RESULTS", str(tmp_path))
    directory = tmp_path / "synthetic"
    directory.mkdir()
    (directory / "geometric.csv").write_text(
        "detector,kind,magnitude,pair_id,corner_error_px,success,runtime_s\n"
        "sift,translation,0,pscd/example,0,True,1\n", encoding="utf-8")
    (directory / "geometric.json").write_text('{"created": "current", "datasets": {"pscd": 1}}')
    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app/pages/evaluate.py")).run()

    assert not page.exception
    assert not page.get("plotly_chart")

@pytest.mark.parametrize("explicit_dataset", [False, True])
def test_geometric_page_shows_error_and_success_per_dataset(tmp_path, monkeypatch, explicit_dataset):
    monkeypatch.setenv("STREETCHANGE_RESULTS", str(tmp_path))
    evaluation = tmp_path / "eval"
    evaluation.mkdir()
    (evaluation / "summary.csv").write_text("dataset,variant\n")
    (evaluation / "run.json").write_text('{"created": "current"}')
    directory = tmp_path / "synthetic"
    directory.mkdir()
    (directory / "geometric.json").write_text(
        '{"created": "current", "datasets": {"pscd": 1, "vlcmucd": 1}}')
    columns = "detector,kind,magnitude,pair_id,corner_error_px,success,runtime_s"
    if explicit_dataset:
        csv = ("dataset," + columns + "\npscd,sift,translation,0,one,0,True,1\n"
               "vlcmucd,sift,translation,0,two,10,False,1\n")
    else:
        csv = (columns + "\nsift,translation,0,pscd/one,0,True,1\n"
               "sift,translation,0,vlcmucd/two,10,False,1\n")
    (directory / "geometric.csv").write_text(csv)
    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app/pages/evaluate.py")).run()

    assert not page.exception
    elements = [item for item in page if item.type in {"markdown", "plotly_chart"}]
    assert [item.type for item in elements] == ["markdown", "plotly_chart", "plotly_chart"] * 2
    assert [item.value for item in elements[::3]] == ["**PSCD: Translation**", "**VL-CMU-CD: Translation**"]
