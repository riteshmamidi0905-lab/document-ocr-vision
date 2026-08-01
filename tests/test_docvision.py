import numpy as np
import pytest

from docvision import (
    make_receipt, rotate, preprocess, binarize, to_gray, estimate_skew,
    read_text, read_words, parse_fields, field_accuracy, cer, wer,
    text_line_boxes, cloud_available,
)


def test_receipt_has_ground_truth():
    r = make_receipt(seed=1)
    assert r.fields["vendor"] and r.fields["date"].startswith("2024-")
    assert r.fields["total"] > 0
    assert r.image.size[0] > 100


def test_metrics_edit_distance():
    assert cer("hello world", "hello world") == 0.0
    assert wer("a b c d", "a b c d") == 0.0
    assert 0 < cer("hello", "hallo") < 0.5
    assert wer("a b c d", "a x c d") == pytest.approx(0.25)


def test_ocr_reads_generated_text():
    r = make_receipt(seed=2)
    text = read_text(r.image)
    assert r.fields["vendor"].split()[0] in text
    # clean synthetic render should be read very accurately
    assert cer(r.text, text) < 0.15


def test_field_extraction_accurate():
    r = make_receipt(seed=3)
    fields = parse_fields(read_text(r.image))
    acc = field_accuracy(fields, r.fields)
    assert acc["date"] and acc["total"]


def test_preprocess_and_layout():
    r = make_receipt(seed=4)
    binary = preprocess(r.image, do_denoise=False)
    assert binary.dtype == np.uint8
    boxes = text_line_boxes(binary)
    assert len(boxes) >= 4          # vendor, date, items, total lines


def test_deskew_recovers_rotation():
    r = make_receipt(seed=5)
    rotated = rotate(r.image, 6)
    gray = to_gray(rotated)
    ang = estimate_skew(gray)
    # skew estimate should detect a non-trivial rotation
    assert abs(ang) > 1.0


def test_ocr_words_have_confidence():
    r = make_receipt(seed=6)
    res = read_words(r.image)
    assert len(res.words) > 3
    assert 0 <= res.mean_conf <= 100


def test_cloud_available_is_bool():
    assert isinstance(cloud_available(), bool)
