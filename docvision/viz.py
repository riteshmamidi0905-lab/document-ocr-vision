"""Charts + HTML dashboard for the OCR pipeline."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def fig_pipeline(original: np.ndarray, binary: np.ndarray,
                 boxes: List[Tuple[int, int, int, int]]):
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.2))
    ax[0].imshow(original, cmap="gray"); ax[0].set_title("Original"); ax[0].axis("off")
    ax[1].imshow(binary, cmap="gray"); ax[1].set_title("Preprocessed"); ax[1].axis("off")
    boxed = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    for (x, y, w, h) in boxes:
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (66, 133, 244), 2)
    ax[2].imshow(boxed); ax[2].set_title(f"Layout — {len(boxes)} lines"); ax[2].axis("off")
    return fig


def fig_metrics(cer_v: float, wer_v: float, field_acc: float):
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["CER", "WER", "field acc"], [cer_v, wer_v, field_acc],
                  color=["#EA4335", "#FBBC04", "#34A853"])
    ax.set_ylim(0, 1.05); ax.set_title("OCR quality (lower CER/WER = better)")
    for b, v in zip(bars, [cer_v, wer_v, field_acc]):
        ax.text(b.get_x() + b.get_width() / 2, v + .02, f"{v:.2f}", ha="center")
    return fig


def build_dashboard(original, binary, boxes, cer_v, wer_v, field_acc,
                    fields: Dict[str, object], out_path: Path) -> Path:
    pipe_img = _b64(fig_pipeline(original, binary, boxes))
    met_img = _b64(fig_metrics(cer_v, wer_v, field_acc))
    items = fields.get("items", [])
    item_rows = "".join(
        f"<tr><td>{it['name']}</td><td>${it['price']:.2f}</td></tr>" for it in items
    )
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Document OCR &amp; Vision — Dashboard</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0d1117;color:#e6edf3}}
 header{{padding:28px 32px;background:linear-gradient(90deg,#34A853,#4285F4)}}
 header h1{{margin:0;font-size:22px}} header p{{margin:6px 0 0;opacity:.9}}
 .grid{{display:grid;grid-template-columns:2fr 1fr;gap:20px;padding:24px 32px}}
 .card{{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:18px}}
 .card h2{{font-size:13px;margin:0 0 12px;color:#8b949e;text-transform:uppercase;letter-spacing:.5px}}
 .wide{{grid-column:1/-1}} img{{max-width:100%;border-radius:8px}}
 table{{width:100%;border-collapse:collapse;font-size:14px}}
 td{{padding:6px 10px;border-bottom:1px solid #21262d}} .k{{color:#8b949e}}
</style></head><body>
<header><h1>Document OCR &amp; Vision</h1>
<p>Preprocess → layout detection → Tesseract OCR → structured field extraction</p></header>
<div class="grid">
 <div class="card wide"><h2>Pipeline</h2><img src="data:image/png;base64,{pipe_img}"></div>
 <div class="card"><h2>Extracted fields</h2>
   <table>
     <tr><td class="k">Vendor</td><td>{fields.get('vendor','—')}</td></tr>
     <tr><td class="k">Date</td><td>{fields.get('date','—')}</td></tr>
     <tr><td class="k">Total</td><td>${fields.get('total','—')}</td></tr>
   </table>
   <h2 style="margin-top:16px">Line items</h2>
   <table>{item_rows}</table></div>
 <div class="card"><h2>OCR quality</h2><img src="data:image/png;base64,{met_img}"></div>
</div></body></html>"""
    out_path.write_text(html, encoding="utf-8")
    return out_path
