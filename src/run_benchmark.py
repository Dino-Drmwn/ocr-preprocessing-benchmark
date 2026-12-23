"""Run each planned page × condition × treatment × OCR engine cell."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import cv2

from src.common import load_config, resolve_project_path
from src.ocr_engine import make_engine
from src.preprocess import TREATMENTS, apply_treatment
from src.evaluate import normalize, compute_metrics

COLUMNS = ["page_id", "split", "book_id", "condition", "degradation", "severity", "treatment", "engine",
           "order_index", "repeat", "seed", "cer_pct", "wer_pct", "tprep_ms", "toct_ms", "ttotal_ms",
           "repeat_text_identical", "status", "retry_count", "error", "ocr_text"]


def read_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    return {row["page_id"]: row for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}


def _read_image(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def run_benchmark(config: dict, split: str = "pilot", engines: list[str] | None = None, resume: bool = False) -> int:
    ds, ev = config["dataset"], config["evaluation"]
    manifest_path = resolve_project_path(ds["degradation_manifest_path"])
    if not manifest_path.exists():
        raise FileNotFoundError("Degradation manifest is missing. Run the renderer and degrader first.")
    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        all_images = list(csv.DictReader(stream))
    images = [row for row in all_images if split == "all" or row["split"] == split]
    truths = read_jsonl(resolve_project_path(ds["ground_truth_path"]))
    test_pages = {p["page_id"] for p in images}
    if not test_pages:
        raise ValueError(f"No images found for split={split}")
    engines = engines or list(config["ocr_engines"].keys())
    unknown = set(engines) - set(config["ocr_engines"])
    if unknown:
        raise ValueError(f"Unknown engines: {sorted(unknown)}")
    output = resolve_project_path(ev["observations_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    completed: set[tuple] = set()
    if resume and output.exists():
        with output.open(newline="", encoding="utf-8-sig") as stream:
            existing_rows = list(csv.DictReader(stream))
        successful_repeats: dict[tuple, set[int]] = {}
        for row in existing_rows:
            if row["status"] == "ok" and row.get("repeat"):
                key = (row["page_id"], row["condition"], row["treatment"], row["engine"])
                successful_repeats.setdefault(key, set()).add(int(row["repeat"]))
        expected_repeats = set(range(1, int(ev["timing_repeats"]) + 1))
        completed = {key for key, repeats in successful_repeats.items() if expected_repeats.issubset(repeats)}
        # A process may stop while writing the repeat rows for one cell. Drop only
        # incomplete successful rows before rerunning that cell to prevent duplicates.
        stale_keys = set(successful_repeats) - completed
        if stale_keys:
            with output.open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS)
                writer.writeheader()
                for row in existing_rows:
                    key = (row["page_id"], row["condition"], row["treatment"], row["engine"])
                    if row["status"] == "ok" and key in stale_keys:
                        continue
                    writer.writerow(row)
    first_write = not (resume and output.exists())
    engine_objects = {name: make_engine(name, config) for name in engines}
    # Use a pilot image even for test-only runs; warm-up is excluded from results and timings.
    warmup_candidates = [r for r in all_images if r["split"] == "pilot" and r["condition"] == "clean"]
    if not warmup_candidates:
        warmup_candidates = [r for r in images if r["condition"] == "clean"]
    if not warmup_candidates:
        raise ValueError("No clean image is available for the OCR warm-up")
    warmup = warmup_candidates[0]
    warm_image = _read_image(resolve_project_path(warmup["image_path"]))
    for engine in engine_objects.values():
        engine.predict(warm_image)
    page_groups: dict[str, list[dict]] = {}
    for row in images:
        page_groups.setdefault(row["page_id"], []).append(row)
    rows_written = 0
    params = config["preprocessing"]["params"]
    with output.open("a" if resume and not first_write else "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        if first_write:
            writer.writeheader()
        for page_index, (page_id, conditions) in enumerate(sorted(page_groups.items())):
            plan = [(cond, treatment, engine_name) for cond in conditions for treatment in TREATMENTS for engine_name in engines]
            order_seed = int(config["seed"]["global"]) + sum((i + 1) * ord(ch) for i, ch in enumerate(page_id))
            random.Random(order_seed).shuffle(plan)
            for order_index, (cond, treatment, engine_name) in enumerate(plan, start=1):
                key = (page_id, cond["condition"], treatment, engine_name)
                if key in completed:
                    continue
                source_image = _read_image(resolve_project_path(cond["image_path"]))
                engine = engine_objects[engine_name]
                outputs, prep_times, ocr_times, errors = [], [], [], []
                retry_count = 0
                status = "ok"
                for repeat in range(1, int(ev["timing_repeats"]) + 1):
                    attempt = 0
                    while True:
                        try:
                            t0 = time.perf_counter()
                            processed = apply_treatment(source_image, treatment, params)
                            prep_ms = (time.perf_counter() - t0) * 1000.0
                            t0 = time.perf_counter()
                            text = engine.predict(processed)
                            ocr_ms = (time.perf_counter() - t0) * 1000.0
                            prep_times.append(prep_ms)
                            ocr_times.append(ocr_ms)
                            outputs.append(text)
                            break
                        except Exception as exc:
                            errors.append(f"{type(exc).__name__}: {exc}")
                            if attempt < int(ev.get("retry_failed_once", True)):
                                attempt += 1
                                retry_count += 1
                                continue
                            status = "failed"
                            break
                    if status == "failed":
                        break
                gt = truths[page_id]["text"]
                if outputs:
                    metrics = [compute_metrics(gt, prediction) for prediction in outputs]
                    avg_cer = sum(x["cer_pct"] for x in metrics) / len(metrics)
                    avg_wer = sum(x["wer_pct"] for x in metrics) / len(metrics)
                    text_identical = int(len({normalize(x) for x in outputs}) == 1)
                    last_text = outputs[-1]
                    tprep = sum(prep_times) / len(prep_times)
                    tocr = sum(ocr_times) / len(ocr_times)
                else:
                    avg_cer = avg_wer = tprep = tocr = ""
                    text_identical = 0
                    last_text = ""
                # Write one row per measured repeat so repeated runs remain visible and are not treated as new pages.
                for repeat in range(1, len(outputs) + 1):
                    writer.writerow({"page_id": page_id, "split": cond["split"], "book_id": cond["book_id"],
                                     "condition": cond["condition"], "degradation": cond["degradation"], "severity": cond["severity"],
                                     "treatment": treatment, "engine": engine_name, "order_index": order_index, "repeat": repeat,
                                     "seed": cond["seed"], "cer_pct": metrics[repeat - 1]["cer_pct"], "wer_pct": metrics[repeat - 1]["wer_pct"],
                                     "tprep_ms": prep_times[repeat - 1], "toct_ms": ocr_times[repeat - 1],
                                     "ttotal_ms": prep_times[repeat - 1] + ocr_times[repeat - 1],
                                     "repeat_text_identical": text_identical, "status": status, "retry_count": retry_count,
                                     "error": " | ".join(errors), "ocr_text": outputs[repeat - 1]})
                if not outputs:
                    writer.writerow({"page_id": page_id, "split": cond["split"], "book_id": cond["book_id"],
                                     "condition": cond["condition"], "degradation": cond["degradation"], "severity": cond["severity"],
                                     "treatment": treatment, "engine": engine_name, "order_index": order_index, "repeat": 0,
                                     "seed": cond["seed"], "status": status, "retry_count": retry_count, "error": " | ".join(errors)})
                rows_written += 1
            stream.flush()
    print(f"Processed {rows_written} benchmark cells for split={split}; results: {output}")
    return rows_written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--split", choices=["pilot", "test", "all"], default="pilot")
    parser.add_argument("--engine", choices=["tesseract", "paddleocr", "all"], default="all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    # Keep the CPU timing environment controlled before importing OCR wrappers.
    os.environ["OMP_THREAD_LIMIT"] = "1"
    config = load_config(args.config)
    engine_names = list(config["ocr_engines"]) if args.engine == "all" else [args.engine]
    run_benchmark(config, args.split, engine_names, args.resume)


if __name__ == "__main__":
    main()
