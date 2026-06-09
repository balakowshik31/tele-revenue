"""Functions for loading and validating the Telco churn dataset."""

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
}


def validate_telco_data(data: pd.DataFrame) -> None:
    """Raise a helpful error when required Telco columns are missing."""
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")


def load_telco_data(path: str | Path) -> pd.DataFrame:
    """Load the raw Telco CSV and validate its schema."""
    data = pd.read_csv(path)
    validate_telco_data(data)
    return data


def clean_telco_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean blank TotalCharges rows and return a safe copy."""
    cleaned = data.copy()
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned = cleaned.dropna(subset=["TotalCharges"]).reset_index(drop=True)
    return cleaned
