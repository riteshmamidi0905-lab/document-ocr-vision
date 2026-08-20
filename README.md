> **▶ [Live demo](https://riteshmamidi0905-lab.github.io/demos/document-ocr-vision.html)** — the interactive extraction dashboard (pipeline stages, extracted fields, OCR quality) this project generates.

# Document OCR & Vision (`docvision`)

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Tesseract](https://img.shields.io/badge/OCR-Tesseract-3776AB)
![Tests](https://img.shields.io/badge/tests-8%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end **document-AI pipeline**: take a noisy, possibly skewed receipt or
invoice image, clean it up with OpenCV, find the text regions, run **Tesseract
OCR**, and extract **structured fields** (vendor, date, total, line items) —
then *measure* how well it did with from-scratch **CER / WER** and field
accuracy. The same OCR step maps onto **Google Cloud Vision** for photos,
handwriting, and 50+ languages (`docvision/cloud.py`).

```
image → preprocess (denoise · deskew · binarize) → layout (text-line boxes)
      → Tesseract OCR → field parser → {vendor, date, total, items}
      → CER / WER / field-accuracy against ground truth
```

![dashboard](docs/dashboard.png)

## Why it's built this way

- **Ground-truth by construction** — documents are *generated* (with Pillow),
  so we know the exact text and totals and can quantify OCR quality instead of
  eyeballing it. Point the same pipeline at real scans and only the input
  changes.
- **Real preprocessing** — Otsu binarization, non-local-means denoising, and
  **skew estimation + correction** via `cv2.minAreaRect`. Deskew recovers a
  6° rotation in the tests.
- **Layout analysis** — morphological dilation + contours group characters into
  **text-line boxes** in reading order (the blue boxes in the dashboard).
- **Structured extraction** — regex field parser pulls vendor / date / total /
  line items and validates them against the truth.
- **Cloud-swappable** — `CloudVisionOCR` mirrors the local API onto Google
  Cloud Vision `document_text_detection`.

## Results (seeded run, 12 documents)

```
Mean CER        : 0.000   (character error rate)
Mean WER        : 0.000   (word error rate)
Field accuracy  : 1.000   (vendor + date + total)
```

> OCR is perfect on the clean synthetic renders — the value is the *measured*,
> reproducible pipeline (add `noise=`/rotation to stress-test it). On real-world
> photos, switch to the Cloud Vision backend with one line.

## Quickstart

```bash
git clone https://github.com/riteshmamidi0905-lab/document-ocr-vision.git
cd document-ocr-vision
sudo apt-get install -y tesseract-ocr      # the only system dependency
pip install -e ".[dev]"

python examples/run.py   # OCRs 12 receipts, writes docs/dashboard.html
pytest -q                # 8 passing tests
```

```python
from docvision import make_receipt, preprocess, read_text, parse_fields

r = make_receipt(seed=0)
fields = parse_fields(read_text(preprocess(r.image)))
print(fields["vendor"], fields["date"], fields["total"])
```

## The Google Cloud path

```python
# pip install google-cloud-vision ; export GOOGLE_APPLICATION_CREDENTIALS=key.json
from docvision.cloud import CloudVisionOCR
CloudVisionOCR().document_text(open("scan.png", "rb").read())
```

## Project layout

```
docvision/
  generate.py    # synthetic receipts/invoices with ground truth (Pillow)
  preprocess.py  # OpenCV grayscale, denoise, deskew, binarize
  layout.py      # text-line region detection (morphology + contours)
  ocr.py         # Tesseract wrapper: text + word boxes + confidence
  parse.py       # structured field extraction (vendor/date/total/items)
  metrics.py     # CER / WER via edit distance (from scratch)
  cloud.py       # optional Google Cloud Vision backend
  viz.py         # 3-panel pipeline view + metrics + HTML dashboard
examples/run.py
tests/           # 8 passing tests
```

## License

MIT © Ritesh Mamidi
