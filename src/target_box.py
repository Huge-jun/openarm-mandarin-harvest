"""OpenCV target selection and box coordinates for the top camera."""

import cv2
import numpy as np

TARGET_CHOICES = ("leftmost", "upper", "lower", "single")


def mandarin_contours(image, *, hue_max=36):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (9, 105, 110), (hue_max, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return sorted(contours, key=cv2.contourArea, reverse=True)[:2]


def overlap(first, second):
    x, y, w, h = first
    other_x, other_y, other_w, other_h = second
    width = max(0, min(x + w, other_x + other_w) - max(x, other_x))
    height = max(0, min(y + h, other_y + other_h) - max(y, other_y))
    intersection = width * height
    return intersection / (w * h + other_w * other_h - intersection)


class TargetBox:
    def __init__(self, target):
        self.target = target
        self.previous = None

    def read(self, rgb):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        boxes = [cv2.boundingRect(contour) for contour in mandarin_contours(bgr)]
        if self.previous is None:
            if not boxes:
                return np.zeros(4, dtype=np.float32)
            if self.target == "single" or len(boxes) == 1:
                box = boxes[0]
            elif self.target == "leftmost":
                box = min(boxes, key=lambda box: box[0] + box[2] / 2)
            else:
                boxes.sort(key=lambda box: box[1] + box[3] / 2)
                box = boxes[0 if self.target == "upper" else 1]
        else:
            box = max(boxes, key=lambda candidate: overlap(self.previous, candidate), default=None)
            if box is None or overlap(self.previous, box) == 0:
                return np.zeros(4, dtype=np.float32)
        self.previous = box
        x, y, width, height = box
        frame_height, frame_width = rgb.shape[:2]
        return np.array([
            (x + width / 2) / frame_width, (y + height / 2) / frame_height,
            width / frame_width, height / frame_height,
        ], dtype=np.float32)
