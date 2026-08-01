"""Turn raw OCR text into structured fields (vendor, date, total, line items)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_MONEY = re.compile(r"\$\s?(\d[\d,]*\.\d{2})")
_TOTAL = re.compile(r"(?:TOTAL|Total)\D*\$?\s?(\d[\d,]*\.\d{2})")
_ITEM = re.compile(r"^([A-Za-z][A-Za-z ]+?)\s+\$?\s?(\d+\.\d{2})")


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_fields(text: str) -> Dict[str, object]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out: Dict[str, object] = {}

    # vendor: first non-empty line without digits/currency
    for ln in lines:
        if not any(c.isdigit() for c in ln) and "$" not in ln:
            out["vendor"] = ln
            break

    m = _DATE.search(text)
    if m:
        out["date"] = m.group(1)

    tm = _TOTAL.search(text)
    if tm:
        out["total"] = _num(tm.group(1))
    else:
        amounts = [_num(a) for a in _MONEY.findall(text)]
        if amounts:
            out["total"] = max(amounts)   # fallback: largest amount

    items: List[Dict[str, object]] = []
    for ln in lines:
        im = _ITEM.match(ln)
        if im and "total" not in ln.lower() and "subtotal" not in ln.lower() \
                and "tax" not in ln.lower():
            items.append({"name": im.group(1).strip(), "price": _num(im.group(2))})
    out["items"] = items
    return out


def field_accuracy(pred: Dict[str, object], truth: Dict[str, object]
                   ) -> Dict[str, bool]:
    """Compare the high-value fields the parser is responsible for."""
    def close(a, b):
        try:
            return abs(float(a) - float(b)) < 0.01
        except (TypeError, ValueError):
            return False
    return {
        "vendor": pred.get("vendor") == truth.get("vendor"),
        "date": pred.get("date") == truth.get("date"),
        "total": close(pred.get("total"), truth.get("total")),
    }
