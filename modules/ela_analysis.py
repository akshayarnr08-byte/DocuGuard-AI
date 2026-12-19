"""Error Level Analysis (ELA) module using JPEG recompression."""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import Image

import config


def _compute_ela_block_inconsistency(ela_gray: np.ndarray, grid_size: int = 8) -> float:
    """Measure variation in mean ELA intensity across spatial blocks."""
    h, w = ela_gray.shape[:2]
    bh = max(1, h // grid_size)
    bw = max(1, w // grid_size)
    block_means = []
    for r in range(grid_size):
        for c in range(grid_size):
            patch = ela_gray[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
            if patch.size > 0:
                block_means.append(float(np.mean(patch)))
    if not block_means:
        return 0.0
    return float(np.std(block_means))


def perform_ela(
    image: Image.Image,
    quality: int = config.ELA_JPEG_QUALITY,
    scale: int = config.ELA_VISUAL_SCALE,
    target_size: tuple[int, int] | None = config.ANALYSIS_SIZE,
) -> dict[str, Any]:
    """Perform Error Level Analysis by recompressing the image as JPEG.

    Args:
        image: Input PIL image.
        quality: JPEG recompression quality (1-100).
        scale: Visual amplification multiplier for difference display.
        target_size: Optional (width, height) resize before ELA for consistency.

    Returns:
        Dictionary containing ELA visual maps, highlighted regions, and statistics.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a PIL.Image.Image instance.")

    rgb_image = image.convert("RGB")
    if target_size is not None and rgb_image.size != target_size:
        rgb_image = rgb_image.resize(target_size, Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    rgb_image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)

    with Image.open(buffer) as recomp_img:
        recomp_rgb = np.array(recomp_img.convert("RGB"), dtype=np.int16)

    orig_rgb = np.array(rgb_image, dtype=np.int16)
    raw_diff = np.abs(orig_rgb - recomp_rgb).astype(np.uint8)
    ela_gray_raw = np.mean(raw_diff.astype(np.float32), axis=2)

    ela_mean = float(np.mean(ela_gray_raw))
    ela_std = float(np.std(ela_gray_raw))
    ela_max = float(np.max(ela_gray_raw))
    ela_p95 = float(np.percentile(ela_gray_raw, config.ELA_HIGHLIGHT_PERCENTILE))

    high_threshold = max(6.0, ela_mean + 2.5 * ela_std)
    high_mask = (ela_gray_raw > high_threshold).astype(np.uint8) * 255
    ela_high_ratio = float(np.mean(ela_gray_raw > high_threshold))
    ela_block_inconsistency = _compute_ela_block_inconsistency(ela_gray_raw, grid_size=8)

    # Amplified RGB difference map
    ela_amplified_rgb = np.clip(raw_diff.astype(np.float32) * scale, 0, 255).astype(np.uint8)

    # Inferno heatmap of amplified grayscale ELA
    ela_gray_vis = np.clip(ela_gray_raw * scale, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(ela_gray_vis, cv2.COLORMAP_INFERNO)
    ela_heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Highlight contiguous regions with elevated compression difference
    kernel = np.ones((5, 5), np.uint8)
    dilated_mask = cv2.dilate(high_mask, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    highlighted_regions = []
    ela_highlighted_rgb = np.array(rgb_image, dtype=np.uint8).copy()
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= 64:  # Ignore tiny isolated single-pixel noise
            x, y, w, h = cv2.boundingRect(cnt)
            highlighted_regions.append((int(x), int(y), int(w), int(h)))
            cv2.rectangle(ela_highlighted_rgb, (x, y), (x + w, y + h), (239, 68, 68), 2)

    explanation = (
        "Error Level Analysis (ELA) measures pixel-level differences after recompressing "
        f"the image at JPEG quality {quality}. Regions that were edited or saved at a "
        "different compression level may show brighter error responses. However, ELA is an "
        "investigative indicator—not proof of tampering—because sharp text edges, PNG-to-JPEG "
        "conversions, and prior re-saving can also elevate ELA intensity."
    )

    return {
        "ela_mean": ela_mean,
        "ela_std": ela_std,
        "ela_max": ela_max,
        "ela_p95": ela_p95,
        "ela_high_ratio": ela_high_ratio,
        "ela_block_inconsistency": ela_block_inconsistency,
        "ela_raw_gray": ela_gray_raw,
        "ela_amplified_rgb": ela_amplified_rgb,
        "ela_heatmap_rgb": ela_heatmap_rgb,
        "ela_highlighted_rgb": ela_highlighted_rgb,
        "highlighted_regions": highlighted_regions,
        "explanation": explanation,
    }
