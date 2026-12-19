"""Random Forest model training and evaluation pipeline for DocuGuard AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import config
from modules.feature_extraction import FEATURE_NAMES
from scripts.generate_dataset import generate_synthetic_dataset


def train_and_evaluate_model(regenerate_dataset: bool = False) -> dict[str, Any]:
    """Train Random Forest classifier using template-isolated train/test splits.

    Args:
        regenerate_dataset: If True, regenerates the synthetic dataset before training.

    Returns:
        Dictionary of actual evaluation metrics and model metadata.
    """
    if regenerate_dataset or not config.DATASET_FEATURES_PATH.exists():
        print("Synthetic feature dataset not found or regeneration requested. Generating dataset...")
        generate_synthetic_dataset()

    df = pd.read_csv(config.DATASET_FEATURES_PATH)
    required_cols = {"split", "label", "template_id", *FEATURE_NAMES}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset CSV is missing required columns: {sorted(missing)}")

    train_df = df[df["split"] == "train"].copy()
    test_df = df[df["split"] == "test"].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("Both train and test splits must be non-empty.")

    # Verify zero template leakage between splits
    overlap = set(train_df["template_id"]).intersection(set(test_df["template_id"]))
    if overlap:
        raise RuntimeError(f"Data leakage detected! Overlapping template IDs: {sorted(overlap)}")

    X_train = train_df[FEATURE_NAMES]
    y_train = train_df["label"].astype(int)
    X_test = test_df[FEATURE_NAMES]
    y_test = test_df["label"].astype(int)

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    importances = {
        name: round(float(score), 6)
        for name, score in zip(FEATURE_NAMES, model.feature_importances_)
    }
    sorted_importances = dict(
        sorted(importances.items(), key=lambda item: item[1], reverse=True)
    )

    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_bundle = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "decision_threshold": config.DECISION_THRESHOLD,
        "trained_at": trained_at,
        "model_type": "RandomForestClassifier",
        "project_version": config.PROJECT_VERSION,
    }
    joblib.dump(model_bundle, config.MODEL_PATH)

    metrics_payload: dict[str, Any] = {
        "model_type": "RandomForestClassifier",
        "trained_at": trained_at,
        "random_seed": config.RANDOM_SEED,
        "decision_threshold": config.DECISION_THRESHOLD,
        "total_samples": int(len(df)),
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "train_templates": int(train_df["template_id"].nunique()),
        "test_templates": int(test_df["template_id"].nunique()),
        "train_class_balance": {
            "untampered_0": int((y_train == 0).sum()),
            "tampered_1": int((y_train == 1).sum()),
        },
        "test_class_balance": {
            "untampered_0": int((y_test == 0).sum()),
            "tampered_1": int((y_test == 1).sum()),
        },
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["Untampered (0)", "Tampered (1)"],
            output_dict=True,
            zero_division=0,
        ),
        "feature_importances": sorted_importances,
        "evaluation_note": (
            "Metrics are computed on held-out synthetic document templates that were "
            "completely unseen during training. They reflect synthetic screening performance "
            "rather than real-world legal document benchmarks."
        ),
    }

    config.METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def main() -> None:
    metrics = train_and_evaluate_model()
    print("DocuGuard AI Model Training Complete")
    print(f"  Model saved to:   {config.MODEL_PATH}")
    print(f"  Metrics saved to: {config.METRICS_PATH}")
    print(
        f"  Train/Test split: {metrics['train_samples']} train ({metrics['train_templates']} templates) / "
        f"{metrics['test_samples']} test ({metrics['test_templates']} templates)"
    )
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-score:  {metrics['f1_score']:.4f}")
    print(f"  Confusion Matrix (rows=actual [0,1], cols=pred [0,1]): {metrics['confusion_matrix']}")


if __name__ == "__main__":
    main()
