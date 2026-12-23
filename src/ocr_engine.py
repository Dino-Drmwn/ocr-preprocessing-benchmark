"""Local adapters for Tesseract 5 and PaddleOCR PP-OCRv5."""
from __future__ import annotations

import os
import re
from typing import Any

import cv2
import numpy as np
from PIL import Image


class TesseractEngine:
    name = "tesseract"

    def __init__(self, config: dict[str, Any]):
        import pytesseract
        self._pytesseract = pytesseract
        self.settings = config["ocr_engines"]["tesseract"]
        if self.settings.get("executable"):
            self._pytesseract.pytesseract.tesseract_cmd = self.settings["executable"]
        os.environ["OMP_THREAD_LIMIT"] = str(self.settings["omp_thread_limit"])

    def predict(self, image: np.ndarray) -> str:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        pil_image = Image.fromarray(gray)
        args = f"--oem {self.settings['oem']} --psm {self.settings['psm']}"
        return self._pytesseract.image_to_string(
            pil_image, lang=self.settings["lang"], config=args,
            timeout=int(self.settings.get("timeout_seconds", 60)),
        )


class PaddleOCREngine:
    name = "paddleocr"

    def __init__(self, config: dict[str, Any]):
        from paddleocr import PaddleOCR
        settings = config["ocr_engines"]["paddleocr"]
        kwargs = {
            "lang": settings["lang"],
            "ocr_version": settings["ocr_version"],
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
            "device": settings["device"],
            "cpu_threads": int(settings["cpu_threads"]),
        }
        # `engine` is pinned in config so installations use the same inference backend.
        kwargs["engine"] = settings["engine"]
        self._pipeline = PaddleOCR(**kwargs)

    @staticmethod
    def _payload(result: Any) -> dict:
        if isinstance(result, dict):
            return result
        value = getattr(result, "json", None)
        if callable(value):
            value = value()
        if isinstance(value, str):
            import json
            value = json.loads(value)
        if isinstance(value, dict):
            return value
        value = getattr(result, "res", None)
        if isinstance(value, dict):
            return value
        raise TypeError("Unsupported PaddleOCR result format. Inspect the installed model API.")

    def predict(self, image: np.ndarray) -> str:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        results = self._pipeline.predict(image)
        if not results:
            return ""
        payload = self._payload(results[0])
        payload = payload.get("res", payload)
        texts = payload.get("rec_texts", [])
        boxes = payload.get("rec_boxes", payload.get("dt_polys", []))
        texts = [] if texts is None else texts
        boxes = [] if boxes is None else boxes
        if len(texts) == 0:
            return ""
        entries = []
        for i, text in enumerate(texts):
            if not str(text).strip():
                continue
            box = np.asarray(boxes[i]).reshape(-1, 2) if i < len(boxes) else np.array([[i, i]])
            entries.append((float(box[:, 1].mean()), float(box[:, 0].mean()), str(text)))
        # The corpus uses one column; order boxes top-to-bottom, then left-to-right.
        entries.sort(key=lambda item: (round(item[0] / 20), item[1]))
        return "\n".join(item[2] for item in entries)


def make_engine(name: str, config: dict[str, Any]):
    if name == "tesseract":
        return TesseractEngine(config)
    if name == "paddleocr":
        return PaddleOCREngine(config)
    raise ValueError(f"Unknown OCR engine: {name}")
