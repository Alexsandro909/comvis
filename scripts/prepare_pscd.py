"""Prepare PSCD Views for Inspect, evaluation, and detector training."""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from streetchange.paths import data_dir


WIDTH, HEIGHT = 1024, 768
HEADINGS = range(0, 360, 45)
BLOCK_SIZE = 10


def find_raw_root(base):
    candidates = {base, *(folder.parent for folder in base.rglob("t0"))}
    roots = [root for root in candidates if (root / "t0").is_dir() and (root / "t1").is_dir()]
    if len(roots) != 1:
        raise ValueError(f"Expected one PSCD root under {base}; pass --raw-root")
    return roots[0]


def view_maps(shape):
    height, width = shape
    # The released 4096x1152 PNGs start at row 384 of a 4096x2048 sphere.
    # https://sakuradaken.net/pscd/static/images/trim.jpeg
    full_height = width / 2
    if (height, width) == (1152, 4096):
        top = 384
    elif height == full_height:
        top = 0
    else:
        raise ValueError(f"Unsupported PSCD panorama dimensions: {width}x{height}")

    # A horizontal 90-degree field of view gives a focal length of WIDTH / 2
    # for square pixels. Longitude zero is at the panorama's centre.
    x = (np.arange(WIDTH) + 0.5 - WIDTH / 2) / (WIDTH / 2)
    y = (HEIGHT / 2 - np.arange(HEIGHT) - 0.5) / (WIDTH / 2)
    lon = np.arctan(x)[None, :]
    lat = np.arctan(y[:, None] / np.sqrt(1 + x**2))
    map_y = (0.5 - lat / np.pi) * full_height - 0.5 - top
    covered = (map_y >= -0.5) & (map_y < height - 0.5)
    map_y = np.clip(map_y, 0, height - 1).astype(np.float32)
    for heading in HEADINGS:
        map_x = ((lon + np.deg2rad(heading)) / (2 * np.pi) + 0.5) * width - 0.5
        yield heading, np.broadcast_to(map_x, (HEIGHT, WIDTH)).astype(np.float32), map_y, covered


def read(path, flags):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return image


def write(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def assignments(names):
    blocks = sorted({int(name.stem) // BLOCK_SIZE for name in names})
    first = max(1, round(len(blocks) * 0.6))
    second = max(first, round(len(blocks) * 0.8))
    return {
        block: split
        for split, group in zip(
            ("train", "dev", "test"), (blocks[:first], blocks[first:second], blocks[second:])
        )
        for block in group
    }


def prepare(raw, output):
    names = sorted(p.name for p in (raw / "t0").glob("*.png"))
    if not names or names != sorted(p.name for p in (raw / "t1").glob("*.png")):
        raise ValueError("PSCD t0 and t1 must contain matching PNG filenames")
    blocks = assignments([Path(name) for name in names])
    split = {}
    maps = {}
    for name in names:
        before, after = (read(raw / time / name, cv2.IMREAD_COLOR) for time in ("t0", "t1"))
        gt = read(raw / "mask" / name, cv2.IMREAD_GRAYSCALE)
        if before.shape != after.shape or gt.shape != before.shape[:2]:
            raise ValueError(f"Mismatched panorama and mask dimensions for {name}")
        index = Path(name).stem
        block = int(index) // BLOCK_SIZE
        if gt.shape not in maps:
            maps[gt.shape] = list(view_maps(gt.shape))
        for heading, map_x, map_y, covered in maps[gt.shape]:
            pair_id = f"{index}_{heading:03}"
            directory = output / "pairs" / pair_id
            directory.mkdir(parents=True, exist_ok=True)
            for filename, image in (("before.png", before), ("after.png", after), ("gt.png", gt)):
                interpolation = cv2.INTER_NEAREST if filename == "gt.png" else cv2.INTER_LINEAR
                view = cv2.remap(image, map_x, map_y, interpolation, borderMode=cv2.BORDER_WRAP)
                view[~covered] = 0
                write(directory / filename, view)
            write(directory / "valid.png", covered.astype(np.uint8) * 255)
            meta = {
                "dataset": "pscd",
                "pair_id": pair_id,
                "location": f"panorama-index-block-{block:03}",
                "panorama_id": index,
                "heading_deg": heading,
            }
            (directory / "meta.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
            split[pair_id] = blocks[block]
    (output / "split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=os.environ.get("PSCD_RAW_ROOT"))
    args = parser.parse_args()
    data = data_dir()
    raw = args.raw_root or find_raw_root(data / "raw" / "PSCD")
    prepare(raw, data / "prepared" / "pscd")


if __name__ == "__main__":
    main()
