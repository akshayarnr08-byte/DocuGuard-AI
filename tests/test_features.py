"""Automated tests for the shared forensic feature extraction pipeline."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from modules.feature_extraction import (
    FEATURE_NAMES,
    extract_features,
    features_to_vector,
)


def _create_document_image() -> Image.Image:
    img = Image.new("RGB", (600, 600), color=(245, 247, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 570, 570], outline=(30, 60, 110), width=3)
    for idx in range(6):
        y = 80 + idx * 60
        draw.text((60, y), f"Row {idx + 1}: Sample verification entry #{idx * 17}", fill=(20, 25, 35))
    return img


def test_extract_features_completeness_and_finiteness() -> None:
    img = _create_document_image()
    features, artifacts = extract_features(img)

    assert list(features.keys()) == FEATURE_NAMES
    for name, value in features.items():
        assert isinstance(value, float), f"Feature {name} should be float"
        assert math.isfinite(value), f"Feature {name} is not finite: {value}"

    assert "preprocessing" in artifacts
    assert "ela" in artifacts
    assert "copy_move" in artifacts

    vec = features_to_vector(features)
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (len(FEATURE_NAMES),)
    assert vec.dtype == np.float64
