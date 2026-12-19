"""Automated tests for prediction output structure, missing-model handling, and PDF export."""

from __future__ import annotations

import pandas as pd
from PIL import Image, ImageDraw
from sklearn.ensemble import RandomForestClassifier

import config
from modules.feature_extraction import FEATURE_NAMES
from modules.prediction import load_trained_model, predict_document
from modules.report_generator import generate_pdf_report


def _sample_doc() -> Image.Image:
    img = Image.new("RGB", (512, 512), color=(250, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 460, 140], fill=(25, 55, 105))
    draw.text((70, 85), "Sample Screening Document", fill=(255, 255, 255))
    return img


def test_missing_model_returns_graceful_response(tmp_path) -> None:
    missing_path = tmp_path / "does_not_exist.joblib"
    assert load_trained_model(missing_path) is None

    # Passing a non-existent path via monkeypatched config or explicit missing check
    # Verify predict_document handles missing bundle gracefully when config model is absent
    orig_path = config.MODEL_PATH
    try:
        config.MODEL_PATH = missing_path
        res = predict_document(_sample_doc(), model_bundle=None)
    finally:
        config.MODEL_PATH = orig_path

    assert res["model_available"] is False
    assert res["suspiciousness_score"] is None
    assert "artifacts" in res
    assert "features" in res


def test_prediction_output_structure_and_pdf_generation() -> None:
    # Build a small deterministic RandomForest in memory to verify prediction schema
    rng = pd.DataFrame(
        [
            {name: float(idx + val) for idx, name in enumerate(FEATURE_NAMES)}
            for val in (0.1, 0.2, 5.0, 6.0)
        ]
    )
    y = [0, 0, 1, 1]
    clf = RandomForestClassifier(n_estimators=10, random_state=42)
    clf.fit(rng, y)
    bundle = {
        "model": clf,
        "feature_names": FEATURE_NAMES,
        "decision_threshold": 0.5,
    }

    res = predict_document(_sample_doc(), model_bundle=bundle)
    assert res["model_available"] is True
    assert res["predicted_class"] in (0, 1)
    assert res["classification_label"] in (
        config.LABEL_NO_STRONG_INDICATORS,
        config.LABEL_POTENTIAL_INDICATORS,
    )
    assert 0.0 <= res["suspiciousness_score"] <= 100.0
    assert 0.0 <= res["synthetic_probability"] <= 1.0
    assert len(res["observations"]) >= 3
    assert "not a calibrated real-world probability" in res["score_interpretation_note"].lower()

    pdf_bytes = generate_pdf_report("sample_doc.png", res)
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000
