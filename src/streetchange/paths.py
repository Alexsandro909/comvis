"""Locations of local datasets, evaluation results, and trained models."""

import os
from pathlib import Path


def data_dir() -> Path:
    return _directory("data")


def results_dir() -> Path:
    return _directory("results")


def models_dir() -> Path:
    return _directory("models")


def _directory(name: str) -> Path:
    configured = os.environ.get(f"STREETCHANGE_{name.upper()}") or name
    return (Path.cwd() / Path(configured).expanduser()).resolve()
