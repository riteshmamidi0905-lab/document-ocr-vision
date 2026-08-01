"""docvision — document OCR & vision pipeline.

Synthetic document generation with ground truth, OpenCV preprocessing
(denoise/deskew/binarize), layout analysis, Tesseract OCR, structured field
extraction, CER/WER metrics, and an optional Google Cloud Vision backend.
"""

from .generate import make_receipt, rotate, Receipt, VENDORS, ITEMS
from .preprocess import preprocess, to_gray, binarize, deskew, estimate_skew
from .ocr import read_text, read_words, OCRResult, Word
from .parse import parse_fields, field_accuracy
from .metrics import cer, wer
from .layout import text_line_boxes
from .cloud import CloudVisionOCR, cloud_available

__all__ = [
    "make_receipt", "rotate", "Receipt", "VENDORS", "ITEMS",
    "preprocess", "to_gray", "binarize", "deskew", "estimate_skew",
    "read_text", "read_words", "OCRResult", "Word",
    "parse_fields", "field_accuracy", "cer", "wer",
    "text_line_boxes", "CloudVisionOCR", "cloud_available",
]
__version__ = "0.1.0"
