"""HOG + linear SVM vehicle detection at working resolution."""


import cv2

from .types import TransientBox, TransientKind


MODEL_FILENAME = "vehicle_hog_svm.joblib"
# PSCD train crops have a median width/height of 1.19. Use the nearest
# 8-pixel HOG cell grid at 64 pixels tall (80 x 64).
WINDOW = (80, 64)
STRIDE = (8, 8)
PYRAMID_STEP = 1.2


def vehicle_hog():
    return cv2.HOGDescriptor(WINDOW, (16, 16), (8, 8), (8, 8), 9, 1, -1, 0, 0.2, True)


class VehicleDetector:
    def __init__(self, model):
        self.hog = vehicle_hog()
        self.hog.setSVMDetector(model["svm"])
        self.threshold = model["threshold"]

    def windows(self, image, threshold):
        """Yield each pyramid layer and its scored windows in layer coordinates."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        win_w, win_h = WINDOW
        scale = 1.0
        while round(width / scale) >= win_w and round(height / scale) >= win_h:
            size = (round(width / scale), round(height / scale))
            layer = gray if scale == 1.0 else cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            points, scores = self.hog.detect(layer, hitThreshold=threshold, winStride=STRIDE)
            yield layer, points, scores
            scale *= PYRAMID_STEP

    def detect(self, image):
        height, width = image.shape[:2]
        win_w, win_h = WINDOW
        boxes, scores = [], []
        for layer, points, weights in self.windows(image, self.threshold):
            sx, sy = width / layer.shape[1], height / layer.shape[0]
            for (x, y), weight in zip(points, weights):
                left, top = round(x * sx), round(y * sy)
                right, bottom = round((x + win_w) * sx), round((y + win_h) * sy)
                boxes.append((left, top, right - left, bottom - top))
                scores.append(float(weight))
        if not boxes:
            return []
        shifted = [score - self.threshold + 1 for score in scores]
        indices = cv2.dnn.NMSBoxes(boxes, shifted, 0.0, 0.35)
        return [TransientBox(boxes[i], TransientKind.VEHICLE, scores[i]) for i in indices]
