from pathlib import Path

import pytest

from streetchange import paths


@pytest.mark.parametrize("name", ["data", "results", "models"])
def test_project_paths_follow_cwd_and_environment(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    variable = f"STREETCHANGE_{name.upper()}"
    monkeypatch.delenv(variable, raising=False)
    directory = getattr(paths, f"{name}_dir")

    assert directory() == tmp_path / name

    monkeypatch.setenv(variable, "custom")
    assert directory() == tmp_path / "custom"

    absolute = Path(tmp_path.anchor) / "street-change"
    monkeypatch.setenv(variable, str(absolute))
    assert directory() == absolute
