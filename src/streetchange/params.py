from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .types import Variant


@dataclass(frozen=True)
class Params:
    working_long_side: int = 1024
    min_inliers: int = 15
    min_overlap: float = 0.5
    border_erode_px: int = 2
    suppress_overlap: float = 0.5
    blur_ksize: int = 5
    diff_threshold: int = 25
    morph_ksize: int = 3
    ratio_test: float = 0.75
    ransac_threshold_px: float = 3.0
    max_features: int = 2000
    min_warp_area_ratio: float = 0.5
    max_warp_perspective: float = 0.3
    registration_sky_mask: bool = True
    nuisance_mask: bool = True
    min_region_area: int = 100
    direction_blur_ksize: int = 5
    direction_floor: float = 0.002
    direction_canny_low: int = 50
    direction_canny_high: int = 150
    direction_min_pixels: int = 50
    direction_ring_px: int = 4
    robust_search_radius: int = 2
    robust_gradient_floor: float = 0.25
    robust_chroma_floor: float = 6.0
    robust_census_floor: int = 1
    robust_min_votes: int = 2
    shadow_min_value_drop: float = 0.2
    shadow_hue_tolerance: int = 8
    shadow_saturation_tolerance: int = 24

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, int | float]) -> Params:
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})

    def id(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


TUNED_PARAMS_PATH = Path("params/tuned.json")


def _read_tuned_params(path):
    try:
        with Path(path).open(encoding="utf-8") as file:
            tuned = json.load(file)
    except FileNotFoundError:
        return {}
    return tuned


def load_params(variant: Variant, path: str | Path = "params/tuned.json") -> Params:
    tuned = _read_tuned_params(path)
    return Params.from_dict(tuned.get(variant, {}))


def tuning_metadata(params: dict[Variant, Params]) -> dict[Variant, dict | None]:
    """Return provenance per matching variant, with None for a default set."""
    tuned = _read_tuned_params(TUNED_PARAMS_PATH)
    return {
        variant: tuned.get("_meta", {}) if variant in tuned else None
        for variant, value in params.items()
        if Params.from_dict(tuned.get(variant, {})) == value
    }


