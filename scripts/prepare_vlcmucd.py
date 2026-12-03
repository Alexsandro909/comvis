"""Prepare the VL-CMU-CD binary255 release under STREETCHANGE_DATA.

Keep rotation 0, map release train sequences to dev and test sequences to
test, and threshold interpolated mask values at >127. This release has
no sky or excluded labels, so every pixel in valid.png is 255.
"""

from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from streetchange.paths import data_dir


def _read_image(path: Path, mode: int) -> np.ndarray:
    image = cv2.imread(str(path), mode)
    if image is None:
        raise OSError(f"Could not read {path}")
    return image


def _write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def main() -> None:
    root = data_dir()
    raw = root / "raw" / "VL-CMU-CD" / "VL-CMU-CD-binary255"
    prepared = root / "prepared" / "vlcmucd"
    splits: dict[str, str] = {}
    sequence_splits: dict[str, str] = {}
    inputs = []
    for release_split, split in [("train", "dev"), ("test", "test")]:
        source = raw / release_split
        paths = sorted((source / "t0").glob("*_0.png"))
        if not paths:
            raise FileNotFoundError(f"No rotation 0 photographs in {source / 't0'}")
        for before_path in paths:
            sequence, _, _, _ = before_path.stem.split("_")
            pair_id = before_path.stem.rsplit("_", 1)[0]
            if sequence_splits.setdefault(sequence, split) != split:
                raise ValueError(f"Sequence {sequence} appears in both release splits")
            splits[pair_id] = split
            inputs.append((source, before_path, pair_id, sequence))

    for source, before_path, pair_id, sequence in inputs:
        before = _read_image(before_path, cv2.IMREAD_COLOR)
        after = _read_image(source / "t1" / before_path.name, cv2.IMREAD_COLOR)
        mask = _read_image(source / "mask" / before_path.name, cv2.IMREAD_GRAYSCALE)
        if before.shape[:2] != mask.shape or after.shape != before.shape:
            raise ValueError(f"Mismatched image dimensions for {pair_id}")
        directory = prepared / "pairs" / pair_id
        directory.mkdir(parents=True, exist_ok=True)
        _write_image(directory / "before.png", before)
        _write_image(directory / "after.png", after)
        _write_image(directory / "gt.png", (mask > 127).astype(np.uint8) * 255)
        _write_image(directory / "valid.png", np.full(mask.shape, 255, dtype=np.uint8))
        meta = {"dataset": "vlcmucd", "pair_id": pair_id, "location": sequence}
        (directory / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")

    with NamedTemporaryFile("w", dir=prepared, encoding="utf-8", delete=False) as manifest:
        pending = Path(manifest.name)
        json.dump(splits, manifest, indent=2, sort_keys=True)
        manifest.write("\n")
    try:
        pending.replace(prepared / "split.json")
    finally:
        pending.unlink(missing_ok=True)
    pair_counts = Counter(splits.values())
    sequence_counts = Counter(sequence_splits.values())
    for split in ("dev", "test"):
        print(f"{split}: {pair_counts[split]} Image Pairs from {sequence_counts[split]} sequences")


if __name__ == "__main__":
    main()
