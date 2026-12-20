"""Training and inference helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .data import FEATURE_NAMES, make_customer_data

DEFAULT_ARTIFACT_DIR = Path("artifacts")
MODEL_FILENAME = "churn_model.joblib"
METRICS_FILENAME = "metrics.json"


def build_model(random_state: int = 42) -> Pipeline:
    """Build the demo estimator pipeline."""
    return Pipeline(
        steps=[
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=8,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            )
        ]
    )


def train_and_save(artifact_dir: Path = DEFAULT_ARTIFACT_DIR, random_state: int = 42) -> dict[str, Any]:
    """Train the model, report held-out metrics, and save artifacts."""
    features, target = make_customer_data(random_state=random_state)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=random_state,
        stratify=target,
    )

    model = build_model(random_state=random_state)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    metrics: dict[str, Any] = {
        "dataset": "synthetic_customer_churn_demo",
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "positive_label": 1,
        "features": FEATURE_NAMES,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "random_state": random_state,
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, artifact_dir / MODEL_FILENAME)
    (artifact_dir / METRICS_FILENAME).write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def load_model(artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> Pipeline:
    """Load a model previously saved by :func:`train_and_save`."""
    model_path = artifact_dir / MODEL_FILENAME
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run the train command first.")
    return joblib.load(model_path)


def predict_customers(records: list[dict[str, Any]], artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> list[dict[str, Any]]:
    """Score customer records after checking the required input schema."""
    if not records:
        return []

    for index, record in enumerate(records):
        missing = [name for name in FEATURE_NAMES if name not in record]
        extra = [name for name in record if name not in FEATURE_NAMES]
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing fields: {', '.join(missing)}")
            if extra:
                details.append(f"unknown fields: {', '.join(extra)}")
            raise ValueError(f"Record {index}: {'; '.join(details)}")

    model = load_model(artifact_dir)
    frame = pd.DataFrame(records, columns=FEATURE_NAMES)
    labels = model.predict(frame)
    probabilities = model.predict_proba(frame)[:, 1]
    return [
        {"prediction": int(label), "churn_probability": round(float(probability), 4)}
        for label, probability in zip(labels, probabilities)
    ]
