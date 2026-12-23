"""Create deterministic, controlled image degradations from clean page images."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from src.common import load_config, resolve_project_path, sha256_file


def add_gaussian_noise(img: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    if img.dtype != np.uint8 or img.ndim not in (2, 3):
        raise ValueError("Expected uint8 grayscale or color image")
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(sigma), img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_gaussian_blur(img: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0:
        raise ValueError("Blur sigma must be positive")
    return cv2.GaussianBlur(img, (0, 0), sigmaX=float(sigma_px), sigmaY=float(sigma_px))


def reduce_contrast(img: np.ndarray, alpha: float) -> np.ndarray:
    if not 0 <= alpha <= 1:
        raise ValueError("Contrast alpha must be between 0 and 1")
    out = 128.0 + float(alpha) * (img.astype(np.float32) - 128.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def sha256_file(path: str | Path) -> str:
    digest = __import__("hashlib").sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_degraded_dataset(config: dict, split: str = "all") -> list[dict]:
    ds = config["dataset"]
    manifest_path = resolve_project_path(ds["manifest_path"])
    if not manifest_path.exists():
        raise FileNotFoundError("Clean dataset manifest is missing. Run src.render_pages first.")
    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        pages = list(csv.DictReader(stream))
    out_root = resolve_project_path(ds["degraded_images_dir"])
    seed_base = int(config["seed"]["global"])
    offset = int(config["seed"].get("page_seed_multiplier", 1000003))
    records: list[dict] = []
    for page in pages:
        if split != "all" and page["split"] != split:
            continue
        clean_path = resolve_project_path(page["image_path"])
        img = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(clean_path)
        page_seed = seed_base + sum((i + 1) * ord(ch) for i, ch in enumerate(page["page_id"])) * offset
        base = {k: page[k] for k in ("page_id", "split", "book_id", "book_title", "font_name")}
        clean_record = {**base, "degradation": "clean", "severity": "none", "condition": "clean", "seed": page_seed, "image_path": str(clean_path.relative_to(resolve_project_path("."))), "image_sha256": sha256_file(clean_path)}
        records.append(clean_record)
        variants: list[tuple[str, str, np.ndarray]] = []
        for level, sigma in config["degradations"]["gaussian_noise_sigma"].items():
            variants.append(("gaussian_noise", level, add_gaussian_noise(img, sigma, page_seed + 11 * len(variants))))
        for level, sigma in config["degradations"]["gaussian_blur_sigma_px"].items():
            variants.append(("gaussian_blur", level, add_gaussian_blur(img, sigma)))
        for level, alpha in config["degradations"]["low_contrast_alpha"].items():
            variants.append(("low_contrast", level, reduce_contrast(img, alpha)))
        for kind, level, image in variants:
            condition = f"{kind}_{level}"
            path = out_root / page["split"] / condition / f"{page['page_id']}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), image):
                raise OSError(f"Could not write image {path}")
            records.append({**base, "degradation": kind, "severity": level, "condition": condition,
                            "seed": page_seed if kind == "gaussian_noise" else "", "image_path": str(path.relative_to(resolve_project_path("."))),
                            "image_sha256": sha256_file(path)})
    result_path = resolve_project_path(ds["degradation_manifest_path"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader(); writer.writerows(records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--split", choices=["pilot", "test", "all"], default="all")
    args = parser.parse_args()
    rows = build_degraded_dataset(load_config(args.config), args.split)
    print(f"Wrote {len(rows)} clean/degraded manifest records")


if __name__ == "__main__":
    main()
