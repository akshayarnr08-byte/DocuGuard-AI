"""Shared forensic feature extraction pipeline for training and prediction."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

from modules.copy_move_detection import detect_copy_move
from modules.ela_analysis import perform_ela
from modules.preprocessing import preprocess_image

FEATURE_NAMES: list[str] = [
    "mean_intensity",
    "std_intensity",
    "image_entropy",
    "edge_density",
    "laplacian_variance",
    "noise_mean",
    "noise_std",
    "noise_block_inconsistency",
    "ela_mean",
    "ela_std",
    "ela_p95",
    "ela_high_ratio",
    "ela_block_inconsistency",
    "copy_move_match_count",
    "copy_move_coherent_count",
    "local_contrast_inconsistency",
]


def compute_image_entropy(gray: np.ndarray) -> float:
    """Compute Shannon entropy (in bits) of an 8-bit grayscale image."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    total = float(hist.sum())
    if total <= 0:
        return 0.0
    probs = hist / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def compute_edge_density(gray: np.ndarray) -> float:
    """Compute the ratio of Canny edge pixels to total pixels."""
    edges = cv2.Canny(gray, threshold1=80, threshold2=180)
    return float(np.mean(edges > 0))


def extract_features(image: Image.Image) -> tuple[dict[str, float], dict[str, Any]]:
    """Extract forensic numerical features and analysis artifacts from an image.

    This single pipeline is used identically during synthetic dataset training
    and live document prediction to prevent feature drift.
    """
    prep = preprocess_image(image)
    gray = prep["gray"]
    resized_pil = prep["resized_pil"]
    quality = prep["quality"]
    noise = prep["noise"]

    ela = perform_ela(resized_pil, target_size=None)
    copy_move = detect_copy_move(prep["resized_rgb"], target_size=None)

    features: dict[str, float] = {
        "mean_intensity": float(np.mean(gray)),
        "std_intensity": float(np.std(gray)),
        "image_entropy": compute_image_entropy(gray),
        "edge_density": compute_edge_density(gray),
        "laplacian_variance": float(quality["laplacian_variance"]),
        "noise_mean": float(noise["noise_mean"]),
        "noise_std": float(noise["noise_std"]),
        "noise_block_inconsistency": float(noise["noise_block_inconsistency"]),
        "ela_mean": float(ela["ela_mean"]),
        "ela_std": float(ela["ela_std"]),
        "ela_p95": float(ela["ela_p95"]),
        "ela_high_ratio": float(ela["ela_high_ratio"]),
        "ela_block_inconsistency": float(ela["ela_block_inconsistency"]),
        "copy_move_match_count": float(copy_move["match_count"]),
        "copy_move_coherent_count": float(copy_move["coherent_match_count"]),
        "local_contrast_inconsistency": float(prep["local_contrast_inconsistency"]),
    }

    artifacts = {
        "preprocessing": prep,
        "ela": ela,
        "copy_move": copy_move,
    }
    return features, artifacts


def features_to_vector(features: dict[str, float]) -> np.ndarray:
    """Convert a feature dictionary into a 1D float64 array ordered by FEATURE_NAMES."""
    return np.array([float(features[name]) for name in FEATURE_NAMES], dtype=np.float64)
