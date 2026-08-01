"""Render synthetic receipts/invoices to images with known ground truth.

Generating the documents ourselves means we know the exact text, totals and
dates — so we can measure OCR character/word error and field-extraction
accuracy quantitatively, offline, with no private data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
VENDORS = ["Blue Bottle Coffee", "City Hardware", "Green Grocer",
           "Metro Pharmacy", "Riverside Books", "Sunrise Diner"]
ITEMS = [("Coffee", 4.50), ("Bagel", 3.25), ("Notebook", 6.00),
         ("Batteries", 8.99), ("Sandwich", 7.50), ("Tea", 3.00),
         ("Pen", 1.75), ("Muffin", 2.95), ("Juice", 4.25), ("Soap", 5.40)]


def _font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


@dataclass
class Receipt:
    image: Image.Image
    text: str                 # ground-truth full text
    fields: Dict[str, object] # vendor, date, total, items
    lines: List[str] = field(default_factory=list)


def make_receipt(seed: int = 0, noise: float = 0.0) -> Receipt:
    rng = np.random.default_rng(seed)
    vendor = str(rng.choice(VENDORS))
    day = int(rng.integers(1, 28)); month = int(rng.integers(1, 12))
    year = 2024
    date = f"{year}-{month:02d}-{day:02d}"
    n_items = int(rng.integers(2, 5))
    idx = rng.choice(len(ITEMS), size=n_items, replace=False)
    chosen = [ITEMS[i] for i in idx]
    subtotal = round(sum(p for _, p in chosen), 2)
    tax = round(subtotal * 0.08, 2)
    total = round(subtotal + tax, 2)

    W, H = 420, 150 + 26 * n_items
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    big, med, small = _font(26), _font(18), _font(16)

    # Render lines exactly as we store them in ground truth (no column padding),
    # so OCR output and reference align cleanly for CER/WER.
    y = 14
    d.text((20, y), vendor, fill="black", font=big); y += 38
    d.text((20, y), f"Date: {date}", fill="black", font=small); y += 28

    lines: List[str] = []
    for name, price in chosen:
        line = f"{name} ${price:.2f}"
        d.text((20, y), line, fill="black", font=med); y += 26
        lines.append(line)
    d.text((20, y), f"Subtotal: ${subtotal:.2f}", fill="black", font=small); y += 24
    d.text((20, y), f"Tax: ${tax:.2f}", fill="black", font=small); y += 24
    d.text((20, y), f"TOTAL: ${total:.2f}", fill="black", font=med)

    if noise > 0:
        arr = np.array(img).astype(np.float32)
        arr += rng.normal(0, noise * 255, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    text = (f"{vendor}\nDate: {date}\n" + "\n".join(lines) +
            f"\nSubtotal: ${subtotal:.2f}\nTax: ${tax:.2f}\nTOTAL: ${total:.2f}")
    # `text` now matches the rendered layout line-for-line.
    fields = {"vendor": vendor, "date": date, "total": total,
              "subtotal": subtotal, "items": chosen}
    return Receipt(image=img, text=text, fields=fields, lines=lines)


def rotate(img: Image.Image, degrees: float) -> Image.Image:
    return img.rotate(degrees, expand=True, fillcolor="white")
