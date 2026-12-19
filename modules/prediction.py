"""Model loading, forensic prediction, and finding explanation logic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from PIL import Image

import config
from modules.feature_extraction import FEATURE_NAMES, extract_features


def is_model_available(model_path: Path | None = None) -> bool:
    """Return True if a trained model artifact exists on disk."""
    path = Path(model_path) if model_path is not None else config.MODEL_PATH
    return path.is_file()


def load_trained_model(model_path: Path | None = None) -> dict[str, Any] | None:
    """Load the saved Joblib model bundle safely without crashing if absent."""
    path = Path(model_path) if model_path is not None else config.MODEL_PATH
    if not path.is_file():
        return None
    try:
        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or "model" not in bundle:
            return None
        return bundle
    except Exception:
        return None


def load_model_metrics(metrics_path: Path | None = None) -> dict[str, Any] | None:
    """Load saved evaluation metrics JSON if available."""
    path = Path(metrics_path) if metrics_path is not None else config.METRICS_PATH
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _build_findings_explanation(
    features: dict[str, float],
    artifacts: dict[str, Any],
    prediction_label: int,
    suspiciousness_score: float,
) -> list[str]:
    """Generate transparent human-readable forensic observations."""
    observations: list[str] = []
    ela = artifacts["ela"]
    copy_move = artifacts["copy_move"]
    quality = artifacts["preprocessing"]["quality"]

    if prediction_label == 1:
        observations.append(
            f"The Random Forest classifier produced a synthetic-model suspiciousness score of "
            f"{suspiciousness_score:.1f}/100, exceeding the screening threshold."
        )
    else:
        observations.append(
            f"The Random Forest classifier produced a synthetic-model suspiciousness score of "
            f"{suspiciousness_score:.1f}/100, which is below the screening threshold."
        )

    # ELA observations
    if features["ela_block_inconsistency"] > 1.2 or features["ela_high_ratio"] > 0.03:
        observations.append(
            f"ELA detected localized compression variation (block inconsistency: "
            f"{features['ela_block_inconsistency']:.2f}, elevated pixel ratio: "
            f"{features['ela_high_ratio'] * 100:.2f}%), with {len(ela['highlighted_regions'])} "
            "highlighted region(s)."
        )
    else:
        observations.append(
            f"ELA error distribution appears relatively uniform across blocks "
            f"(mean: {features['ela_mean']:.2f}, block inconsistency: "
            f"{features['ela_block_inconsistency']:.2f})."
        )

    # Noise observations
    if features["noise_block_inconsistency"] > 0.8:
        observations.append(
            f"Spatial noise analysis shows noticeable block-to-block variation "
            f"(inconsistency: {features['noise_block_inconsistency']:.2f}), which can occur "
            "when external patches are pasted onto a document."
        )
    else:
        observations.append(
            f"High-frequency noise floor is relatively consistent across image blocks "
            f"(mean residual: {features['noise_mean']:.2f}, block inconsistency: "
            f"{features['noise_block_inconsistency']:.2f})."
        )

    # Copy-move observations
    if copy_move["suspicious_detected"]:
        observations.append(
            f"ORB copy-move screening found {copy_move['match_count']} non-local feature "
            f"matches ({copy_move['coherent_match_count']} spatially coherent). Verify manually, "
            "as repeated text glyphs, borders, or logos can trigger heuristic matches."
        )
    else:
        observations.append(
            f"ORB copy-move screening found {copy_move['match_count']} non-local matches "
            f"({copy_move['coherent_match_count']} coherent), indicating no strong duplication pattern."
        )

    # Quality context
    observations.append(
        f"Image quality check: {quality['sharpness_label']} "
        f"(Laplacian variance: {quality['laplacian_variance']:.1f}); {quality['exposure_label']}."
    )

    return observations


def predict_document(
    image: Image.Image,
    model_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full forensic extraction and Random Forest classification on a document image.

    Returns a structured dictionary containing model availability status,
    screening label, synthetic suspiciousness score, features, observations,
    and visual forensic artifacts.
    """
    features, artifacts = extract_features(image)

    bundle = model_bundle if model_bundle is not None else load_trained_model()
    if bundle is None:
        return {
            "model_available": False,
            "error": (
                "Trained model not found. Run `python -m modules.model_training` "
                "to train and save the Random Forest classifier."
            ),
            "predicted_class": None,
            "classification_label": "Model not trained",
            "suspiciousness_score": None,
            "synthetic_probability": None,
            "features": features,
            "observations": [],
            "artifacts": artifacts,
        }

    model = bundle["model"]
    feature_order: list[str] = bundle.get("feature_names", FEATURE_NAMES)
    threshold = float(bundle.get("decision_threshold", config.DECISION_THRESHOLD))

    X_input = pd.DataFrame([{name: features[name] for name in feature_order}], columns=feature_order)
    probabilities = model.predict_proba(X_input)[0]
    tampered_prob = float(probabilities[1])
    suspiciousness_score = round(tampered_prob * 100.0, 2)
    predicted_class = 1 if tampered_prob >= threshold else 0

    classification_label = (
        config.LABEL_POTENTIAL_INDICATORS
        if predicted_class == 1
        else config.LABEL_NO_STRONG_INDICATORS
    )

    observations = _build_findings_explanation(
        features=features,
        artifacts=artifacts,
        prediction_label=predicted_class,
        suspiciousness_score=suspiciousness_score,
    )

    score_interpretation_note = (
        "Score Interpretation: The suspiciousness score (0-100) reflects the Random Forest "
        "model's synthetic-data classification confidence—it is NOT a calibrated real-world "
        "probability of forgery and does not prove fraud."
    )

    return {
        "model_available": True,
        "predicted_class": predicted_class,
        "classification_label": classification_label,
        "suspiciousness_score": suspiciousness_score,
        "synthetic_probability": round(tampered_prob, 4),
        "decision_threshold": threshold,
        "features": features,
        "observations": observations,
        "score_interpretation_note": score_interpretation_note,
        "artifacts": artifacts,
    }
