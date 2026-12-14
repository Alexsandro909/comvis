"""Classical Transient Object detection."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import cv2
import joblib

from . import paths
from .types import TransientBox, TransientKind
from ._vehicle import MODEL_FILENAME, VehicleDetector


class _PeopleDetector:
    vehicle_model_sha256 = None

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, image):
        height, width = image.shape[:2]
        if height < 128 or width < 64:
            return []
        # A 16-pixel stride and 1.1 scale keep 1024-pixel Views responsive.
        boxes, weights = self.hog.detectMultiScale(image, winStride=(16, 16), scale=1.1)
        clipped, scores = [], []
        for (x, y, w, h), weight in zip(boxes, weights):
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(width, int(x + w)), min(height, int(y + h))
            if x2 > x1 and y2 > y1:
                clipped.append([x1, y1, x2-x1, y2-y1])
                scores.append(float(weight))
        if not clipped:
            return []
        # NMS uses a strict score cutoff. Shift scores to keep every HOG result
        # eligible, while preserving their order and the original reported scores.
        offset = max(0.0, 1.0 - min(scores))
        indices = cv2.dnn.NMSBoxes(clipped, [score + offset for score in scores], 0.0, 0.4)
        return [TransientBox(tuple(clipped[int(i)]), TransientKind.PERSON, scores[int(i)])
                for i in indices.flatten()]


class _CombinedDetector:
    def __init__(self, people, vehicles, vehicle_model_sha256):
        self.people = people
        self.vehicles = vehicles
        self.vehicle_model_sha256 = vehicle_model_sha256

    def detect(self, image):
        return self.people.detect(image) + self.vehicles.detect(image)


def default_transient_detector(models_dir=None):
    """Return HOG people detection plus vehicle detection if a local model exists.

    The detector exposes vehicle_model_sha256 for the bytes it loaded, or None.
    """
    people = _PeopleDetector()
    path = (paths.models_dir() if models_dir is None else Path(models_dir)) / MODEL_FILENAME
    try:
        model_bytes = path.read_bytes()
    except FileNotFoundError:
        return people
    vehicles = VehicleDetector(joblib.load(BytesIO(model_bytes)))
    return _CombinedDetector(people, vehicles, sha256(model_bytes).hexdigest())
