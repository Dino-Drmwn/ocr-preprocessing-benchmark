"""Build clean A5 pages with traceable ground truth from Project Gutenberg texts."""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.common import PROJECT_ROOT, load_config, resolve_project_path, sha256_file

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt.utf-8"


def normalize_source_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\ufeff", ""))
    return re.sub(r"\s+", " ", text).strip()


def contains_pii(text: str) -> bool:
    """Conservative exclusion for emails and long numeric contact/ID patterns."""
    patterns = (
        r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}",
        r"\b\+?\d[\d\s().-]{7,}\d\b",
    )
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def extract_body(text: str) -> str:
    """Remove Project Gutenberg wrapper when its standard markers are present."""
    start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.I | re.S)
    end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.I | re.S)
    if start:
        text = text[start.end():]
    if end:
        text = text[:end.start()]
    # Remove plain-text chapter headings and Gutenberg bracket notes while retaining prose.
    text = re.sub(r"\[[^\]]{1,180}\]", " ", text)
    return normalize_source_text(text)


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w’'-]+\b", text, flags=re.UNICODE))


def segment_text(text: str, min_words: int, max_words: int, target_words: int | None = None) -> list[str]:
    """Pack sentence units into balanced pages within word bounds."""
    body = extract_body(text)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", body) if s.strip()]
    target = target_words or (min_words + max_words) // 2
    # Dynamic programming avoids leaving a short final page while preserving sentence
    # boundaries whenever possible. If one sentence exceeds the limit, split at words.
    units: list[str] = []
    for sentence in sentences:
        if word_count(sentence) <= max_words:
            units.append(sentence)
        else:
            words = sentence.split()
            units.extend(" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words))
    sizes = [word_count(unit) for unit in units]
    n = len(units)
    best: list[tuple[float, int] | None] = [None] * (n + 1)
    best[n] = (0.0, n)
    for i in range(n - 1, -1, -1):
        total = 0
        candidate: tuple[float, int] | None = None
        for j in range(i + 1, n + 1):
            total += sizes[j - 1]
            if total > max_words:
                break
            if total < min_words or best[j] is None:
                continue
            cost = abs(total - target) + best[j][0]
            if candidate is None or cost < candidate[0]:
                candidate = (cost, j)
        best[i] = candidate
    if best[0] is None:
        raise ValueError("Text cannot be partitioned into pages within the configured word bounds")
    pages: list[str] = []
    start = 0
    while start < n:
        end = best[start][1]
        pages.append(" ".join(units[start:end]))
        start = end
    pages = [normalize_source_text(p) for p in pages if p.strip()]
    invalid = [(i, word_count(p)) for i, p in enumerate(pages) if not min_words <= word_count(p) <= max_words]
    if invalid:
        raise ValueError(f"Segments outside the configured word bounds: {invalid[:5]}")
    return pages


def download_book(book: dict, books_dir: Path) -> tuple[Path, str]:
    target = books_dir / f"{book['id']}.txt"
    if not target.exists():
        url = GUTENBERG_URL.format(book_id=book["id"])
        request = urllib.request.Request(url, headers={"User-Agent": "OCR-Preprocessing-Benchmark/1.0"})
        with urllib.request.urlopen(request, timeout=45) as response:
            data = response.read()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return target, sha256_file(target)


def _font_path(font_spec: dict) -> Path:
    candidates = [Path(x) for x in font_spec.get("candidates", [])]
    if str(Path("C:/Windows/Fonts").exists()).lower() == "true":
        candidates.append(Path("C:/Windows/Fonts") / font_spec.get("windows_file", ""))
    candidates.extend([
        Path("/usr/share/fonts/truetype/liberation2") / font_spec.get("linux_file", ""),
        Path("/usr/share/fonts/truetype/liberation") / font_spec.get("linux_file", ""),
        resolve_project_path(Path("data/fonts") / font_spec.get("linux_file", "")),
    ])
    for candidate in candidates:
        if candidate and candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Font for {font_spec['name']} not found. Add the configured font file or update config.yaml.")


def render_page(text: str, font_path: Path, config: dict) -> Image.Image:
    ds = config["dataset"]
    dpi = int(ds["dpi"])
    font_px = round(ds["font_size_pt"] * dpi / 72)
    font = ImageFont.truetype(str(font_path), font_px)
    width, height = int(ds["width_px"]), int(ds["height_px"])
    margin_x = round(width * 0.09)
    margin_y = round(height * 0.07)
    content_width = width - 2 * margin_x
    probe = Image.new("RGB", (1, 1))
    draw_probe = ImageDraw.Draw(probe)
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if current and draw_probe.textbbox((0, 0), trial, font=font)[2] > content_width:
            lines.append(current); current = word
        else:
            current = trial
    if current:
        lines.append(current)
    line_height = round(font_px * 1.25)
    if margin_y + line_height * len(lines) > height - margin_y:
        raise ValueError(f"Text does not fit page: {len(lines)} lines at {font_px}px")
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    y = margin_y
    for line in lines:
        draw.text((margin_x, y), line, fill="black", font=font)
        y += line_height
    return image


def build_dataset(config: dict, download: bool = True, split: str = "all") -> list[dict]:
    ds = config["dataset"]
    books_dir = resolve_project_path(ds["books_dir"])
    image_root = resolve_project_path(ds["clean_images_dir"])
    gt_path = resolve_project_path(ds["ground_truth_path"])
    seed = int(config["seed"]["global"])
    book_specs = {str(b["id"]): b for b in ds["books"]}
    if split == "pilot":
        selected = [(str(bid), "pilot", int(ds["pilot_pages"])) for bid in ds["pilot_book_ids"]]
    elif split == "test":
        selected = [(book_id, "test", int(ds["test_pages_per_book"])) for book_id in map(str, ds["test_book_ids"])]
    else:
        selected = [(str(bid), "pilot", int(ds["pilot_pages"])) for bid in ds["pilot_book_ids"]]
        selected += [(book_id, "test", int(ds["test_pages_per_book"])) for book_id in map(str, ds["test_book_ids"])]
    manifest: list[dict] = []
    ground_truth: list[dict] = []
    for book_id, split_name, required_pages in selected:
        spec = book_specs.get(book_id, {"id": book_id, "title": f"Project Gutenberg #{book_id}"})
        book_path, book_hash = download_book(spec, books_dir) if download else (books_dir / f"{book_id}.txt", "")
        if not book_path.is_file():
            raise FileNotFoundError(f"Missing source text: {book_path}. Run with --download or add the text file.")
        raw = book_path.read_text(encoding="utf-8-sig", errors="replace")
        segments = segment_text(raw, int(ds["words_per_page_min"]), int(ds["words_per_page_max"]), int(ds["target_words_per_page"]))
        if len(segments) < required_pages:
            raise ValueError(f"Book #{book_id} has {len(segments)} eligible segments; {required_pages} are required")
        choices = list(range(len(segments)))
        rng = np.random.default_rng(seed + int(book_id))
        chosen = sorted(rng.choice(choices, size=required_pages, replace=False).tolist())
        fonts = list(ds["fonts"])
        font_labels = [fonts[0]["name"]] * (required_pages // 2) + [fonts[1]["name"]] * (required_pages - required_pages // 2)
        rng.shuffle(font_labels)
        for page_no, (segment_index, font_label) in enumerate(zip(chosen, font_labels), start=1):
            text = segments[segment_index]
            if contains_pii(text):
                raise ValueError(f"PII pattern found in source book #{book_id}, segment {segment_index}")
            font_spec = next(x for x in fonts if x["name"] == font_label)
            font_path = _font_path(font_spec)
            page_id = f"{split_name}_{book_id}_{page_no:03d}"
            image_path = image_root / split_name / f"{page_id}.png"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image = render_page(text, font_path, config)
            image.save(image_path, format="PNG", dpi=(int(ds["dpi"]), int(ds["dpi"])))
            row = {
                "page_id": page_id, "split": split_name, "book_id": book_id,
                "book_title": spec.get("title", f"Project Gutenberg #{book_id}"),
                "source_path": str(book_path.relative_to(PROJECT_ROOT)), "source_sha256": book_hash or sha256_file(book_path),
                "segment_index": segment_index, "font_name": font_label, "font_path": str(font_path),
                "font_sha256": sha256_file(font_path), "word_count": word_count(text),
                "image_path": str(image_path.relative_to(PROJECT_ROOT)), "image_sha256": sha256_file(image_path),
                "dpi": int(ds["dpi"]), "seed": seed + int(book_id),
            }
            manifest.append(row)
            ground_truth.append({"page_id": page_id, "split": split_name, "text": text})
    if split == "all":
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        gt_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ground_truth), encoding="utf-8")
        import csv
        manifest_path = resolve_project_path(ds["manifest_path"])
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(manifest[0].keys()))
            writer.writeheader(); writer.writerows(manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--split", choices=["pilot", "test", "all"], default="all")
    parser.add_argument("--no-download", action="store_true", help="Read book text files already placed in data/books")
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = build_dataset(config, download=not args.no_download, split=args.split)
    print(f"Rendered {len(manifest)} pages for split={args.split}")


if __name__ == "__main__":
    main()
