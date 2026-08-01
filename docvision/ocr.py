"""OCR wrapper over Tesseract (pytesseract) with word boxes + confidences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Union

import numpy as np
import pytesseract
from PIL import Image


@dataclass
class Word:
    text: str
    conf: float
    box: tuple  # (x, y, w, h)


@dataclass
class OCRResult:
    text: str
    words: List[Word]

    @property
    def mean_conf(self) -> float:
        cs = [w.conf for w in self.words if w.conf >= 0]
        return float(np.mean(cs)) if cs else 0.0


def _as_pil(img: Union[Image.Image, np.ndarray]) -> Image.Image:
    if isinstance(img, np.ndarray):
        return Image.fromarray(img)
    return img


def read_text(img: Union[Image.Image, np.ndarray]) -> str:
    return pytesseract.image_to_string(_as_pil(img)).strip()


def read_words(img: Union[Image.Image, np.ndarray], min_conf: float = 0.0
               ) -> OCRResult:
    pil = _as_pil(img)
    data = pytesseract.image_to_data(pil, output_type=pytesseract.Output.DICT)
    words: List[Word] = []
    for i in range(len(data["text"])):
        txt = data["text"][i].strip()
        conf = float(data["conf"][i])
        if txt and conf >= min_conf:
            words.append(Word(txt, conf,
                              (data["left"][i], data["top"][i],
                               data["width"][i], data["height"][i])))
    full = " ".join(w.text for w in words)
    return OCRResult(text=full, words=words)
