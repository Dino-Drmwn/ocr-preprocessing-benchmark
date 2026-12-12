"""Sintesis degradasi citra terkontrol (Gaussian noise, Gaussian blur, kontras rendah)."""

import hashlib
import cv2
import numpy as np


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def add_gaussian_noise(img: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, img.shape)
    out = np.clip(img.astype(np.float32) + noise, 0, 255)
    return out.astype(np.uint8)


def add_gaussian_blur(img: np.ndarray, sigma_px: float) -> np.ndarray:
    return cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=sigma_px, sigmaY=sigma_px)


def reduce_contrast(img: np.ndarray, alpha: float) -> np.ndarray:
    out = 128.0 + alpha * (img.astype(np.float32) - 128.0)
    return np.clip(out, 0, 255).astype(np.uint8)
