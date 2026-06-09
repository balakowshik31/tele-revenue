"""Shared model evaluation metrics."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, y_pred, y_probability) -> dict[str, float]:
    """Calculate the assignment classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_probability),
    }


def adjusted_r2_score(y_true, y_pred, feature_count: int) -> float:
    """Calculate adjusted R-squared while validating sample size."""
    sample_count = len(y_true)
    if sample_count <= feature_count + 1:
        raise ValueError("Adjusted R-squared requires more rows than features + 1.")
    r2 = r2_score(y_true, y_pred)
    return 1 - ((1 - r2) * (sample_count - 1) / (sample_count - feature_count - 1))


def regression_metrics(y_true, y_pred, feature_count: int) -> dict[str, float]:
    """Calculate all regression metrics required by the assignment."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2": r2_score(y_true, y_pred),
        "adjusted_r2": adjusted_r2_score(y_true, y_pred, feature_count),
    }
