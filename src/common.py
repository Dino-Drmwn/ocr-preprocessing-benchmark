"""Shared project paths, configuration loading, and deterministic utilities."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    validate_config(config)
    config["_config_path"] = str(config_path.resolve())
    return config


def validate_config(config: dict[str, Any]) -> None:
    required = {"seed", "dataset", "degradations", "preprocessing", "ocr_engines", "evaluation"}
    missing = required - set(config or {})
    if missing:
        raise ValueError(f"Config is missing sections: {sorted(missing)}")
    ds = config["dataset"]
    if ds["width_px"] <= 0 or ds["height_px"] <= 0 or ds["dpi"] <= 0:
        raise ValueError("Dataset dimensions and DPI must be positive")
    if ds["words_per_page_min"] <= 0 or ds["words_per_page_max"] < ds["words_per_page_min"]:
        raise ValueError("Invalid words-per-page bounds")
    sources = ds["books"]
    source_ids = [str(b["id"]) for b in sources]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Each configured Project Gutenberg book ID must be unique")
    ids = list(map(str, ds["test_book_ids"]))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Test book IDs must be a non-empty unique list")
    if not set(ids).issubset(source_ids) or not set(map(str, ds["pilot_book_ids"])).issubset(source_ids):
        raise ValueError("Test and pilot IDs must have corresponding book metadata")
    if len(ds["pilot_book_ids"]) != 1:
        raise ValueError("Exactly one separate pilot book is required")
    if set(map(str, ds["pilot_book_ids"])) & set(ids):
        raise ValueError("Pilot book IDs must not overlap with test books")
    if ds["test_pages_per_book"] * len(ids) != ds["test_pages"]:
        raise ValueError("test_pages must equal test_pages_per_book × number of test books")
    if ds["pilot_pages"] <= 0:
        raise ValueError("pilot_pages must be positive")
    ev = config["evaluation"]
    if int(ev["timing_repeats"]) < 1:
        raise ValueError("Timing repeats must be positive")
    if int(config["ocr_engines"]["tesseract"].get("timeout_seconds", 0)) <= 0:
        raise ValueError("Tesseract timeout must be positive")
    if int(ev["bootstrap_resamples"]) < 100:
        raise ValueError("At least 100 bootstrap resamples are required")


def resolve_project_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
