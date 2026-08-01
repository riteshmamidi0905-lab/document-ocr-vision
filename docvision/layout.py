"""Lightweight document layout analysis: find text-line regions with OpenCV."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def text_line_boxes(binary: np.ndarray, min_width: int = 20,
                    min_height: int = 8) -> List[Tuple[int, int, int, int]]:
    """Detect text-line bounding boxes by morphological dilation + contours."""
    inv = cv2.bitwise_not(binary)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dil = cv2.dilate(inv, kernel, iterations=1)
    contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= min_width and h >= min_height:
            boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: b[1])   # top-to-bottom reading order
    return boxes
