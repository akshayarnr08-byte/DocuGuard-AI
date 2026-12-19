"""Automated tests for Error Level Analysis (ELA) and copy-move detection."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

import config
from modules.copy_move_detection import detect_copy_move
from modules.ela_analysis import perform_ela


def _create_synthetic_doc() -> Image.Image:
    img = Image.new("RGB", (512, 512), color=(248, 248, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 472, 110], fill=(20, 50, 100))
    draw.text((60, 65), "DOCUGUARD TEST DOCUMENT", fill=(255, 255, 255))
    draw.rectangle([60, 150, 240, 260], fill=(210, 220, 235), outline=(40, 70, 120), width=2)
    return img


def test_ela_generation_structure_and_values() -> None:
    img = _create_synthetic_doc()
    ela = perform_ela(img)

    expected_keys = {
        "ela_mean",
        "ela_std",
        "ela_max",
        "ela_p95",
        "ela_high_ratio",
        "ela_block_inconsistency",
        "ela_raw_gray",
        "ela_amplified_rgb",
        "ela_heatmap_rgb",
        "ela_highlighted_rgb",
        "highlighted_regions",
        "explanation",
    }
    assert expected_keys.issubset(ela.keys())
    assert ela["ela_amplified_rgb"].shape == (config.ANALYSIS_SIZE[1], config.ANALYSIS_SIZE[0], 3)
    assert ela["ela_heatmap_rgb"].shape == (config.ANALYSIS_SIZE[1], config.ANALYSIS_SIZE[0], 3)
    assert ela["ela_mean"] >= 0.0
    assert ela["ela_std"] >= 0.0
    assert "not proof of tampering" in ela["explanation"].lower()


def test_copy_move_handles_blank_image_gracefully() -> None:
    blank = Image.new("RGB", (512, 512), color=(255, 255, 255))
    res = detect_copy_move(blank)

    assert res["keypoints_count"] == 0
    assert res["match_count"] == 0
    assert res["coherent_match_count"] == 0
    assert res["suspicious_detected"] is False
    assert res["annotated_image"].shape == (config.ANALYSIS_SIZE[1], config.ANALYSIS_SIZE[0], 3)
    assert "false positives" in res["heuristic_warning"].lower()
