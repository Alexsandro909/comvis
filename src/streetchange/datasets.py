"""Read prepared PSCD Views and VL-CMU-CD Image Pairs."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from .paths import data_dir


@dataclass(frozen=True, eq=False)
class DatasetPair:
    dataset: str
    pair_id: str
    before: np.ndarray
    after: np.ndarray
    gt: np.ndarray
    valid: np.ndarray
    instances: np.ndarray | None
    meta: dict


def _prepared_dir() -> Path:
    return data_dir() / "prepared"


def available_datasets() -> list[str]:
    """List prepared datasets with a split manifest, excluding dot-prefixed backups."""
    return sorted(
        path.parent.name
        for path in _prepared_dir().glob("*/split.json")
        if not path.parent.name.startswith(".") and path.is_file()
    )


def list_pairs(dataset: str, split: str | None = None) -> list[str]:
    """List Image Pair IDs, optionally restricted to a split."""
    manifest = _prepared_dir() / dataset / "split.json"
    splits = json.loads(manifest.read_text(encoding="utf-8"))
    return sorted(pair_id for pair_id, assigned in splits.items() if split is None or split == assigned)


def _read_png(path: Path, mode: int) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), mode)
    if image is None:
        raise ValueError(f"Could not decode {path}")
    return image


def load_pair(dataset: str, pair_id: str) -> DatasetPair:
    """Load BGR photographs, boolean masks, and optional instance labels."""
    directory = _prepared_dir() / dataset / "pairs" / pair_id
    instances = directory / "instances.png"
    return DatasetPair(
        dataset=dataset,
        pair_id=pair_id,
        before=_read_png(directory / "before.png", cv2.IMREAD_COLOR),
        after=_read_png(directory / "after.png", cv2.IMREAD_COLOR),
        gt=_read_png(directory / "gt.png", cv2.IMREAD_GRAYSCALE) != 0,
        valid=_read_png(directory / "valid.png", cv2.IMREAD_GRAYSCALE) != 0,
        instances=_read_png(instances, cv2.IMREAD_UNCHANGED) if instances.is_file() else None,
        meta=json.loads((directory / "meta.json").read_text(encoding="utf-8")),
    )
