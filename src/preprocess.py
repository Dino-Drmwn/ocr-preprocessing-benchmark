"""Seven controlled preprocessing treatments; this module never reads ground truth."""
from __future__ import annotations

import cv2
import numpy as np

TREATMENTS = [
    "P0_baseline", "P1_otsu", "P2_adaptive_threshold", "P3_bilateral",
    "P4_clahe", "P5_unsharp", "P6_pipeline_bilateral_clahe_otsu",
]


def to_gray(img: np.ndarray) -> np.ndarray:
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
        raise ValueError("Image must be a uint8 NumPy array")
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    raise ValueError("Image must be grayscale or 3-channel BGR")


def _validate_params(params: dict) -> None:
    block = int(params["adaptive_block_size"])
    if block <= 1 or block % 2 == 0:
        raise ValueError("adaptive_block_size must be odd and greater than 1")
    for key in ("bilateral_d", "bilateral_sigma_color", "bilateral_sigma_space", "clahe_clip_limit", "unsharp_sigma"):
        if float(params[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    if float(params["unsharp_amount"]) < 0:
        raise ValueError("unsharp_amount must be nonnegative")


def apply_treatment(img: np.ndarray, name: str, params: dict) -> np.ndarray:
    if name not in TREATMENTS:
        raise ValueError(f"Unknown treatment: {name}")
    gray = to_gray(img)
    _validate_params(params)
    if name == "P0_baseline":
        return gray.copy()
    if name == "P1_otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if name == "P2_adaptive_threshold":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, int(params["adaptive_block_size"]), int(params["adaptive_c"]))
    if name == "P3_bilateral":
        return cv2.bilateralFilter(gray, int(params["bilateral_d"]), float(params["bilateral_sigma_color"]), float(params["bilateral_sigma_space"]))
    if name == "P4_clahe":
        clahe = cv2.createCLAHE(clipLimit=float(params["clahe_clip_limit"]), tileGridSize=tuple(params["clahe_tile_grid"]))
        return clahe.apply(gray)
    if name == "P5_unsharp":
        blurred = cv2.GaussianBlur(gray, (0, 0), float(params["unsharp_sigma"]))
        amount = float(params["unsharp_amount"])
        return cv2.addWeighted(gray, 1.0 + amount, blurred, -amount, 0)
    step1 = apply_treatment(gray, "P3_bilateral", params)
    step2 = apply_treatment(step1, "P4_clahe", params)
    return apply_treatment(step2, "P1_otsu", params)
