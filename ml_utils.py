"""Small numpy + scikit-learn utility module used as a CI target repository."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def standardize_features(x: np.ndarray) -> np.ndarray:
    """Standardize columns to zero mean and unit variance, guarding constant columns."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    safe_std = np.where(std == 0.0, 1.0, std)
    return (arr - mean) / safe_std


def split_dataset(
    x: np.ndarray,
    y: np.ndarray,
    *,
    test_size: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perform a deterministic stratified train/test split."""
    return train_test_split(x, y, test_size=test_size, random_state=seed, stratify=y)


def train_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int = 42,
) -> Pipeline:
    """Fit a standardized logistic regression classifier."""
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=seed, max_iter=500)),
        ]
    )
    pipeline.fit(x_train, y_train)
    return pipeline


def evaluate_classifier(
    model: Pipeline,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Compute binary classification metrics on a held-out set."""
    preds = model.predict(x_test)
    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
    }


def predict_top_class(model: Pipeline, x: np.ndarray) -> tuple[list[int], list[float]]:
    """Return the predicted class label and top class probability for each row."""
    probs = model.predict_proba(x)
    idx = np.argmax(probs, axis=1)
    classes = model.named_steps["clf"].classes_
    labels = [int(classes[i]) for i in idx]
    scores = [float(probs[row, col]) for row, col in enumerate(idx)]
    return labels, scores
