"""OpenCV preprocessing that makes OCR robust: grayscale, denoise, threshold,
and deskew. Real scans are noisy and rotated; this is the cleanup stage that
turns them into something Tesseract reads reliably.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def to_gray(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, h=10)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Otsu threshold -> clean black text on white."""
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def estimate_skew(gray: np.ndarray) -> float:
    """Estimate document skew angle (degrees) from the text pixel cloud."""
    inv = cv2.bitwise_not(gray)
    _, th = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(th > 0))
    if len(coords) < 10:
        return 0.0
    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    if angle < -45:
        angle = 90 + angle
    # minAreaRect returns angle for (row,col) coords; normalise to text baseline
    if angle > 45:
        angle -= 90
    return float(angle)


def deskew(gray: np.ndarray) -> np.ndarray:
    angle = estimate_skew(gray)
    if abs(angle) < 0.3:
        return gray
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def preprocess(img: Image.Image, do_denoise: bool = True,
               do_deskew: bool = True) -> np.ndarray:
    """Full cleanup pipeline -> a binarized, deskewed uint8 image."""
    gray = to_gray(img)
    if do_deskew:
        gray = deskew(gray)
    if do_denoise:
        gray = denoise(gray)
    return binarize(gray)
