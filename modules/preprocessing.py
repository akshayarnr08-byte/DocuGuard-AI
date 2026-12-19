"""Image validation, loading, preprocessing, noise, and quality analysis."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config


class InvalidImageError(ValueError):
    """Raised when an uploaded or supplied image fails validation."""


def validate_uploaded_file(file_name: str, file_bytes: bytes) -> tuple[bool, str]:
    """Validate file extension, size, and image decodability.

    Args:
        file_name: Original name of the uploaded file.
        file_bytes: Raw file bytes.

    Returns:
        Tuple of (is_valid, message).
    """
    if not file_name:
        return False, "Missing file name."

    ext = Path(file_name).suffix.lower().lstrip(".")
    if ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(ext_item.upper() for ext_item in config.ALLOWED_EXTENSIONS)
        return False, f"Unsupported file format '.{ext}'. Allowed formats: {allowed}."

    if not file_bytes:
        return False, "Uploaded file is empty."

    if len(file_bytes) > config.MAX_FILE_SIZE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        return (
            False,
            f"File size ({size_mb:.2f} MB) exceeds the {config.MAX_FILE_SIZE_MB} MB limit.",
        )

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.load()
            if img.width < 16 or img.height < 16:
                return False, "Image dimensions are too small (minimum 16x16 pixels)."
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return False, f"Invalid or corrupted image file: {exc}"

    return True, "Valid image file."


def load_image_from_bytes(file_bytes: bytes, file_name: str = "upload.png") -> Image.Image:
    """Safely decode raw bytes into an EXIF-oriented RGB PIL Image."""
    is_valid, msg = validate_uploaded_file(file_name, file_bytes)
    if not is_valid:
        raise InvalidImageError(msg)

    with Image.open(io.BytesIO(file_bytes)) as img:
        oriented = ImageOps.exif_transpose(img)
        return oriented.convert("RGB")


def load_image_from_path(image_path: Path | str) -> Image.Image:
    """Load an image file from disk as an RGB PIL Image."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise InvalidImageError(f"Image file not found: {path}")

    raw_bytes = path.read_bytes()
    return load_image_from_bytes(raw_bytes, file_name=path.name)


def _compute_block_std_map(array_2d: np.ndarray, grid_size: int = 8) -> float:
    """Compute the standard deviation of mean/std values across spatial blocks."""
    h, w = array_2d.shape[:2]
    bh = max(1, h // grid_size)
    bw = max(1, w // grid_size)
    block_values = []
    for r in range(grid_size):
        for c in range(grid_size):
            patch = array_2d[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
            if patch.size > 0:
                block_values.append(float(np.std(patch)))
    if not block_values:
        return 0.0
    return float(np.std(block_values))


def analyze_image_quality(gray: np.ndarray) -> dict[str, Any]:
    """Compute basic quality indicators (sharpness, brightness, contrast)."""
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness_mean = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    dynamic_range = float(np.max(gray) - np.min(gray))

    if laplacian_var < 60.0:
        sharpness_label = "Low sharpness (possible blur or low-resolution scan)"
    elif laplacian_var < 300.0:
        sharpness_label = "Moderate sharpness"
    else:
        sharpness_label = "High edge sharpness"

    if brightness_mean < 70.0:
        exposure_label = "Dark / underexposed"
    elif brightness_mean > 235.0:
        exposure_label = "Very bright / high-key document background"
    else:
        exposure_label = "Balanced brightness"

    return {
        "laplacian_variance": laplacian_var,
        "brightness_mean": brightness_mean,
        "contrast_std": contrast_std,
        "dynamic_range": dynamic_range,
        "sharpness_label": sharpness_label,
        "exposure_label": exposure_label,
    }


def analyze_noise(gray: np.ndarray) -> dict[str, Any]:
    """Estimate high-frequency spatial noise residual and local noise consistency."""
    gray_f = gray.astype(np.float32)
    blurred = cv2.GaussianBlur(gray_f, (5, 5), 0)
    residual = np.abs(gray_f - blurred)

    noise_mean = float(np.mean(residual))
    noise_std = float(np.std(residual))
    noise_block_inconsistency = _compute_block_std_map(residual, grid_size=8)

    # Amplified noise map for visualization
    noise_visual = np.clip(residual * 6.0, 0, 255).astype(np.uint8)

    return {
        "noise_mean": noise_mean,
        "noise_std": noise_std,
        "noise_block_inconsistency": noise_block_inconsistency,
        "noise_residual": residual,
        "noise_visual": noise_visual,
    }


def preprocess_image(
    image: Image.Image,
    target_size: tuple[int, int] = config.ANALYSIS_SIZE,
) -> dict[str, Any]:
    """Run standardized resizing, grayscale conversion, normalization, noise, and quality checks.

    Args:
        image: Input PIL image.
        target_size: (width, height) for standardized analysis.

    Returns:
        Dictionary containing preprocessed arrays and quality/noise metrics.
    """
    if not isinstance(image, Image.Image):
        raise InvalidImageError("Expected a PIL.Image.Image instance.")

    rgb_orig = image.convert("RGB")
    orig_width, orig_height = rgb_orig.size
    orig_arr = np.array(rgb_orig, dtype=np.uint8)

    target_w, target_h = target_size
    interp = (
        cv2.INTER_AREA
        if (orig_width > target_w or orig_height > target_h)
        else cv2.INTER_CUBIC
    )
    resized_rgb = cv2.resize(orig_arr, (target_w, target_h), interpolation=interp)
    resized_pil = Image.fromarray(resized_rgb, mode="RGB")

    gray = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)
    normalized_gray = gray.astype(np.float32) / 255.0

    quality = analyze_image_quality(gray)
    noise = analyze_noise(gray)
    local_contrast_inconsistency = _compute_block_std_map(gray.astype(np.float32), grid_size=8)

    return {
        "original_size": (orig_width, orig_height),
        "analysis_size": target_size,
        "resized_rgb": resized_rgb,
        "resized_pil": resized_pil,
        "gray": gray,
        "normalized_gray": normalized_gray,
        "quality": quality,
        "noise": noise,
        "local_contrast_inconsistency": local_contrast_inconsistency,
    }
