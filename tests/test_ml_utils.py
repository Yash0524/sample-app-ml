"""Deterministic unit tests for ml_utils."""

from __future__ import annotations

import numpy as np
import pytest

from ml_utils import (
    evaluate_classifier,
    predict_top_class,
    split_dataset,
    standardize_features,
    train_classifier,
)


def _make_dataset(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    neg = rng.normal(loc=-2.0, scale=0.6, size=(40, 3))
    pos = rng.normal(loc=2.0, scale=0.6, size=(40, 3))
    x = np.vstack([neg, pos])
    y = np.array([0] * 40 + [1] * 40)
    return x, y


def test_standardize_features_normalizes_and_guards_constants() -> None:
    x = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    out = standardize_features(x)
    assert out.shape == x.shape
    assert np.allclose(out.mean(axis=0), [0.0, 0.0])
    assert np.isclose(out[:, 0].std(), 1.0)
    assert np.allclose(out[:, 1], 0.0)


def test_standardize_features_rejects_1d_input() -> None:
    with pytest.raises(ValueError, match="2D array"):
        standardize_features(np.array([1.0, 2.0, 3.0]))


def test_split_dataset_is_deterministic_and_stratified() -> None:
    x, y = _make_dataset()
    x_tr1, x_te1, y_tr1, y_te1 = split_dataset(x, y, test_size=0.25, seed=42)
    x_tr2, x_te2, y_tr2, y_te2 = split_dataset(x, y, test_size=0.25, seed=42)
    assert np.array_equal(x_tr1, x_tr2)
    assert np.array_equal(x_te1, x_te2)
    assert np.array_equal(y_tr1, y_tr2)
    assert np.array_equal(y_te1, y_te2)
    assert len(y_te1) == 20
    assert (y_te1 == 0).sum() == 10
    assert (y_te1 == 1).sum() == 10


def test_train_evaluate_and_predict_top_class() -> None:
    x, y = _make_dataset()
    x_train, x_test, y_train, y_test = split_dataset(x, y, test_size=0.25, seed=42)
    model = train_classifier(x_train, y_train, seed=42)
    metrics = evaluate_classifier(model, x_test, y_test)
    assert set(metrics) == {"accuracy", "precision", "recall", "f1"}
    assert metrics["accuracy"] >= 0.95
    assert all(0.0 <= val <= 1.0 for val in metrics.values())

    labels, scores = predict_top_class(model, x_test)
    assert len(labels) == len(x_test)
    assert len(scores) == len(x_test)
    assert all(label in (0, 1) for label in labels)
    assert all(0.5 <= score <= 1.0 for score in scores)
