"""Normalisasi teks evaluasi (Unicode NFC), perhitungan CER/WER, & pengukuran waktu."""

import re
import time
import unicodedata
from jiwer import cer, wer


def normalize(text: str) -> str:
    """Aturan normalisasi identik untuk hasil OCR dan ground truth (Modul 06 & 10)."""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def compute_metrics(ground_truth: str, hypothesis: str) -> dict:
    gt = normalize(ground_truth)
    hyp = normalize(hypothesis)
    if not hyp:
        return {"cer_pct": 100.0, "wer_pct": 100.0}
    return {
        "cer_pct": cer(gt, hyp) * 100.0,
        "wer_pct": wer(gt, hyp) * 100.0,
    }


def measure_ms(fn, warmup: int = 1, repeats: int = 3):
    for _ in range(warmup):
        fn()
    elapsed = []
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        elapsed.append((time.perf_counter() - t0) * 1000.0)
    return result, sum(elapsed) / len(elapsed)
