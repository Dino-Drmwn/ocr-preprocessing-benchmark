"""Tujuh perlakuan preprocessing OpenCV (P0–P6). Tidak pernah mengakses ground truth."""

import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def apply_treatment(img: np.ndarray, name: str, params: dict) -> np.ndarray:
    if name == "P0_baseline":
        return img.copy()

    gray = to_gray(img)

    if name == "P1_otsu":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return out

    if name == "P2_adaptive_threshold":
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            params["adaptive_block_size"], params["adaptive_c"],
        )

    if name == "P3_bilateral":
        return cv2.bilateralFilter(
            gray, params["bilateral_d"],
            params["bilateral_sigma_color"], params["bilateral_sigma_space"],
        )

    if name == "P4_clahe":
        clahe = cv2.createCLAHE(
            clipLimit=params["clahe_clip_limit"],
            tileGridSize=tuple(params["clahe_tile_grid"]),
        )
        return clahe.apply(gray)

    if name == "P5_unsharp":
        blurred = cv2.GaussianBlur(gray, (0, 0), params["unsharp_sigma"])
        amount = params["unsharp_amount"]
        return cv2.addWeighted(gray, 1.0 + amount, blurred, -amount, 0)

    if name == "P6_pipeline_bilateral_clahe_otsu":
        step1 = apply_treatment(gray, "P3_bilateral", params)
        step2 = apply_treatment(step1, "P4_clahe", params)
        return apply_treatment(step2, "P1_otsu", params)

    raise ValueError(f"Unknown treatment: {name}")
