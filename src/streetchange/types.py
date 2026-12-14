from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

import numpy as np

from .params import Params


class Variant(StrEnum):
    BASELINE = "baseline"
    PLAIN = "plain"
    ROBUST = "robust"


class FeatureDetector(StrEnum):
    SIFT = "sift"
    ORB = "orb"


class Direction(StrEnum):
    APPEARED = "appeared"
    DISAPPEARED = "disappeared"
    MODIFIED = "modified"


class TransientKind(StrEnum):
    VEHICLE = "vehicle"
    PERSON = "person"


@dataclass(frozen=True, eq=False)
class ChangeRegion:
    bbox: tuple[int, int, int, int]
    area: int
    score: float
    mask: np.ndarray
    direction: Direction | None = None


@dataclass(frozen=True, eq=False)
class SuppressedRegion:
    region: ChangeRegion
    reason: TransientKind

    @property
    def label(self) -> str:
        return f"suppressed: {self.reason.value}"


@dataclass(frozen=True)
class TransientBox:
    bbox: tuple[int, int, int, int]
    kind: TransientKind
    score: float = 1.0


class TransientObjectDetector(Protocol):
    def detect(self, image: np.ndarray) -> list[TransientBox]: ...


@dataclass(frozen=True, eq=False)
class RegistrationQuality:
    inlier_count: int
    inlier_ratio: float
    overlap: float
    homography: np.ndarray


@dataclass(eq=False)
class Analysis:
    variant: Variant
    detector: FeatureDetector | None
    before: np.ndarray
    warped_after: np.ndarray
    mask: np.ndarray
    valid: np.ndarray
    regions: list[ChangeRegion]
    suppressed: list[SuppressedRegion] = field(default_factory=list, kw_only=True)
    registration: RegistrationQuality | None = field(default=None, kw_only=True)
    low_confidence: bool
    scale: float
    runtime_s: float
    params: Params


@dataclass(frozen=True)
class Scores:
    precision: float
    recall: float
    f1: float
    iou: float
    tp: int
    fp: int
    fn: int
    hit_rate: float | None
    false_alarms: int
