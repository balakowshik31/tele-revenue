"""Tests for data cleaning and feature engineering."""

import pandas as pd

from src.data_loader import clean_telco_data, validate_telco_data
from src.preprocessing import add_derived_features


def sample_telco_row() -> pd.DataFrame:
    """Create a minimal valid Telco dataframe for unit tests."""
    return pd.DataFrame(
        {
            "customerID": ["A-1"],
            "gender": ["Female"],
            "SeniorCitizen": [0],
            "Partner": ["Yes"],
            "Dependents": ["No"],
            "tenure": [12],
            "PhoneService": ["Yes"],
            "MultipleLines": ["No"],
            "InternetService": ["DSL"],
            "OnlineSecurity": ["Yes"],
            "OnlineBackup": ["No"],
            "DeviceProtection": ["No"],
            "TechSupport": ["Yes"],
            "StreamingTV": ["No"],
            "StreamingMovies": ["No"],
            "Contract": ["One year"],
            "PaperlessBilling": ["Yes"],
            "PaymentMethod": ["Credit card (automatic)"],
            "MonthlyCharges": [60.0],
            "TotalCharges": ["720.0"],
            "Churn": ["No"],
        }
    )


def test_clean_telco_data_converts_total_charges() -> None:
    """TotalCharges should become numeric after cleaning."""
    cleaned = clean_telco_data(sample_telco_row())
    assert cleaned["TotalCharges"].dtype.kind in "fi"
    assert cleaned.loc[0, "TotalCharges"] == 720.0


def test_add_derived_features_calculates_expected_values() -> None:
    """Derived features should follow documented business definitions."""
    featured = add_derived_features(clean_telco_data(sample_telco_row()))
    assert featured.loc[0, "AvgMonthlySpend"] == 60.0
    assert featured.loc[0, "ServiceCount"] == 3
    assert featured.loc[0, "ContractDuration"] == 12
    assert featured.loc[0, "ContractValue"] == 720.0


def test_validate_telco_data_rejects_missing_columns() -> None:
    """Schema validation should reject incomplete data."""
    incomplete = sample_telco_row().drop(columns="Churn")
    try:
        validate_telco_data(incomplete)
    except ValueError as error:
        assert "Churn" in str(error)
    else:
        raise AssertionError("Expected validate_telco_data to raise ValueError")
