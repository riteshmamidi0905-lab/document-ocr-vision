"""Google Cloud Vision adapter (optional path).

The local pipeline (Tesseract + OpenCV) needs no credentials. For
production-grade OCR on photos, handwriting and 50+ languages:

    pip install google-cloud-vision
    export GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json

    from docvision.cloud import CloudVisionOCR
    CloudVisionOCR().document_text(open("scan.png","rb").read())
"""

from __future__ import annotations

from typing import List


class CloudVisionOCR:
    def __init__(self) -> None:
        try:
            from google.cloud import vision  # type: ignore
        except Exception as exc:  # pragma: no cover - needs SDK
            raise RuntimeError(
                "google-cloud-vision not installed. "
                "pip install google-cloud-vision and set credentials."
            ) from exc
        self._vision = vision
        self._client = vision.ImageAnnotatorClient()

    def document_text(self, image_bytes: bytes) -> str:  # pragma: no cover
        image = self._vision.Image(content=image_bytes)
        resp = self._client.document_text_detection(image=image)
        return resp.full_text_annotation.text

    def labels(self, image_bytes: bytes) -> List[str]:  # pragma: no cover
        image = self._vision.Image(content=image_bytes)
        resp = self._client.label_detection(image=image)
        return [l.description for l in resp.label_annotations]


def cloud_available() -> bool:
    try:
        import google.cloud.vision  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False
