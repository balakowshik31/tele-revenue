"""Feature engineering and preprocessing for Telco customer data."""

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BINARY_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

MULTI_CATEGORY_COLUMNS = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
]

NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


@dataclass
class PreprocessingArtifacts:
    """Fitted preprocessing objects used to reproduce transformations."""

    scaler: StandardScaler
    encoder: OneHotEncoder


def add_derived_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create spend, service-count, contract-duration and value features."""
    featured = data.copy()
    safe_tenure = featured["tenure"].replace(0, 1)
    featured["AvgMonthlySpend"] = featured["TotalCharges"] / safe_tenure
    featured["ServiceCount"] = sum(
        featured[column].eq("Yes").astype(int) for column in SERVICE_COLUMNS
    )
    duration_map = {"Month-to-month": 1, "One year": 12, "Two year": 24}
    featured["ContractDuration"] = featured["Contract"].map(duration_map)
    featured["ContractValue"] = (
        featured["MonthlyCharges"] * featured["ContractDuration"]
    )
    return featured


def build_raw_preprocessor(data: pd.DataFrame) -> ColumnTransformer:
    """Build a reusable transformer for raw model input columns."""
    categorical_columns = data.select_dtypes(include="object").columns.tolist()
    categorical_columns = [
        column for column in categorical_columns if column not in {"customerID", "Churn"}
    ]
    numeric_columns = [
        column
        for column in data.select_dtypes(exclude="object").columns
        if column != "SeniorCitizen"
    ]
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_columns,
            ),
        ],
        remainder="passthrough",
    )


def fit_standalone_artifacts(data: pd.DataFrame) -> PreprocessingArtifacts:
    """Fit standalone scaler and encoder artifacts for saved reproducibility."""
    scaler = StandardScaler().fit(data[NUMERIC_COLUMNS])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
        data[MULTI_CATEGORY_COLUMNS]
    )
    return PreprocessingArtifacts(scaler=scaler, encoder=encoder)
