"""Tests for model-evaluation helpers."""

import numpy as np

from src.evaluation import classification_metrics, regression_metrics


def test_classification_metrics_for_perfect_predictions() -> None:
    """Perfect classification should produce metric values of one."""
    target = np.array([0, 1, 0, 1])
    metrics = classification_metrics(target, target, np.array([0.1, 0.9, 0.2, 0.8]))
    assert all(value == 1.0 for value in metrics.values())


def test_regression_metrics_for_perfect_predictions() -> None:
    """Perfect regression predictions should have zero error and R2 of one."""
    target = np.arange(10, dtype=float)
    metrics = regression_metrics(target, target, feature_count=2)
    assert metrics["mae"] == 0
    assert metrics["mse"] == 0
    assert metrics["rmse"] == 0
    assert metrics["r2"] == 1
    assert metrics["adjusted_r2"] == 1
