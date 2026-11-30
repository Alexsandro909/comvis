"""Public interface for Street Change Detection."""

from .analysis import analyze
from .params import Params, load_params
from .photos import load_photo, map_bbox
from .scoring import corner_error, score
from .types import (
    Analysis,
    ChangeRegion,
    Direction,
    FeatureDetector,
    RegistrationQuality,
    Scores,
    SuppressedRegion,
    TransientBox,
    TransientKind,
    TransientObjectDetector,
    Variant,
)

__all__ = [
    "Analysis",
    "ChangeRegion",
    "Direction",
    "FeatureDetector",
    "Params",
    "RegistrationQuality",
    "Scores",
    "SuppressedRegion",
    "TransientBox",
    "TransientKind",
    "TransientObjectDetector",
    "Variant",
    "analyze",
    "corner_error",
    "load_params",
    "load_photo",
    "map_bbox",
    "score",
]
