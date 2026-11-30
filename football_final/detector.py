"""Replaceable detector before a fixed tracker; optional per-frame pitch gating."""
import cv2
import numpy as np


def pitch_keep(image, xyxy, minimum_fraction=0.10):
    """Green field heuristic, NOT player/referee classification or homography.

    Recomputed per frame to avoid a fixed polygon under camera motion. If the
    largest green region is too small, fail open and record the fallback.
    """
    if len(xyxy) == 0:
        return np.ones(0, dtype=bool), False
    small = cv2.resize(image, (320, 180))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([25, 35, 25]), np.array([95, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea) if contours else None
    if largest is None or cv2.contourArea(largest) < mask.size * minimum_fraction:
        return np.ones(len(xyxy), dtype=bool), True
    field = np.zeros_like(mask)
    cv2.drawContours(field, [largest], -1, 255, cv2.FILLED)
    field = cv2.dilate(field, np.ones((7, 7), np.uint8))
    x = np.clip(((xyxy[:, 0] + xyxy[:, 2]) / 2 / image.shape[1] * 320).astype(int), 0, 319)
    y = np.clip((xyxy[:, 3] / image.shape[0] * 180).astype(int), 0, 179)
    return field[y, x] > 0, False


class Detector:
    def __init__(self, weights, target_name, common, field_filter=False):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        # Reject accidental use of an untrained/mislabelled head.
        self.classes = [k for k, name in self.model.names.items() if name == target_name]
        if len(self.classes) != 1:
            raise ValueError(f'Expected exactly one {target_name!r} class, got {self.model.names}')
        self.common = common
        self.field_filter = field_filter

    def predict(self, image):
        c = self.common
        result = self.model.predict(image, classes=self.classes, conf=c['conf'], iou=c['nms_iou'],
                                    imgsz=c['imgsz'], device=c['device'], max_det=c['max_det'],
                                    verbose=False, save=False)[0]
        raw = result.boxes.cpu().numpy()
        keep, fallback = pitch_keep(image, raw.xyxy) if self.field_filter else (np.ones(len(raw), dtype=bool), False)
        return raw, raw[keep], fallback
