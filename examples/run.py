"""OCR a batch of synthetic receipts, measure quality, build a dashboard.

    python examples/run.py
"""

from pathlib import Path

import numpy as np

from docvision import (
    make_receipt, preprocess, to_gray, read_text, parse_fields,
    field_accuracy, cer, wer, text_line_boxes, cloud_available,
)
from docvision import viz

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    cers, wers, field_hits, field_total = [], [], 0, 0
    for seed in range(12):
        r = make_receipt(seed=seed)
        text = read_text(r.image)
        cers.append(cer(r.text, text)); wers.append(wer(r.text, text))
        acc = field_accuracy(parse_fields(text), r.fields)
        field_hits += sum(acc.values()); field_total += len(acc)

    mcer, mwer = float(np.mean(cers)), float(np.mean(wers))
    facc = field_hits / field_total
    print(f"Mean CER: {mcer:.3f}  Mean WER: {mwer:.3f}  Field accuracy: {facc:.3f}")
    print("Cloud Vision SDK available:", cloud_available())

    # dashboard from one example
    r = make_receipt(seed=0)
    binary = preprocess(r.image, do_denoise=False)
    boxes = text_line_boxes(binary)
    fields = parse_fields(read_text(r.image))
    (ROOT / "docs").mkdir(exist_ok=True)
    out = viz.build_dashboard(to_gray(r.image), binary, boxes, mcer, mwer, facc,
                              fields, ROOT / "docs" / "dashboard.html")
    print("Wrote", out)


if __name__ == "__main__":
    main()
