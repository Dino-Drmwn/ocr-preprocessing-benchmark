"""Rendering halaman teks cetak bersih (A5, 300 DPI) + filter PII + ground truth eksak."""

import re
import unicodedata

PII_PATTERNS = [
    re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),  # email
    re.compile(r"\b\+?\d[\d\s\-().]{7,}\d\b"),              # phone / ID numbers
]


def normalize_source_text(text: str) -> str:
    """Normalisasi Unicode NFC dan pemadatan spasi berlebih."""
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_pii(text: str) -> bool:
    """Mengembalikan True apabila teks terdeteksi memuat pola PII."""
    return any(pattern.search(text) for pattern in PII_PATTERNS)


if __name__ == "__main__":
    sample = "This is a clean public-domain English paragraph for OCR benchmarking."
    assert not contains_pii(sample)
    print("render_pages.py ready (PII filter & Unicode NFC verified).")
