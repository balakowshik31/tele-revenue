"""Tests for required model search spaces."""

from src.classifiers import classifier_search_spaces
from src.regressors import REGRESSION_LEAKAGE_COLUMNS, regressor_search_spaces


def test_all_required_classifiers_are_available() -> None:
    """The classifier factory should include all five required algorithms."""
    assert set(classifier_search_spaces()) == {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "SVM",
        "KNN",
    }


def test_all_required_regressors_are_available() -> None:
    """The regressor factory should include all seven required algorithms."""
    assert set(regressor_search_spaces()) == {
        "Linear Regression",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "Decision Tree",
        "Random Forest",
        "SVR",
    }


def test_regression_target_derived_features_are_excluded() -> None:
    """Target-derived columns must be marked as regression leakage."""
    assert "AvgMonthlySpend" in REGRESSION_LEAKAGE_COLUMNS
    assert "ContractValue" in REGRESSION_LEAKAGE_COLUMNS
