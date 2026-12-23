"""Text normalization, CER/WER, paired summaries, timing, and stable JSON parsing."""
from __future__ import annotations

import re
import time
import unicodedata
from typing import Callable

try:
    from rapidfuzz.distance import Levenshtein
except ImportError:  # Small-input fallback for tests and minimal installations.
    Levenshtein = None


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", text).strip()


def _edit_distance(a, b) -> int:
    if Levenshtein is not None:
        return int(Levenshtein.distance(a, b))
    # Memory-efficient fallback. Normal benchmark installations use RapidFuzz's C++ code.
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def compute_metrics(ground_truth: str, hypothesis: str) -> dict[str, float]:
    gt, hyp = normalize(ground_truth), normalize(hypothesis)
    if not gt:
        raise ValueError("Ground truth cannot be empty")
    gt_words, hyp_words = gt.split(), hyp.split()
    return {"cer_pct": float(_edit_distance(gt, hyp) / len(gt) * 100.0),
            "wer_pct": float(_edit_distance(gt_words, hyp_words) / len(gt_words) * 100.0)}


def measure_ms(fn: Callable, repeats: int = 3) -> tuple[object, list[float]]:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    values, timings = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        values.append(fn())
        timings.append((time.perf_counter() - start) * 1000.0)
    return values[-1], timings


def summarize_predictions(outputs: list[str], ground_truth: str) -> dict[str, float]:
    if not outputs:
        raise ValueError("At least one OCR prediction is required")
    values = [compute_metrics(ground_truth, x) for x in outputs]
    return {
        "cer_pct": sum(x["cer_pct"] for x in values) / len(values),
        "wer_pct": sum(x["wer_pct"] for x in values) / len(values),
        "repeat_text_identical": float(len({normalize(x) for x in outputs}) == 1),
    }
