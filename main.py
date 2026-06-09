"""Orchestrate the TeleConnect churn prediction and revenue forecasting pipeline."""

import logging
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.svm import SVC, SVR
import joblib

from src.utils import (
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    MODELS_DIR,
    ensure_project_directories,
    RANDOM_STATE,
)
from src.data_loader import load_telco_data, clean_telco_data
from src.preprocessing import add_derived_features, fit_standalone_artifacts
from src.generate_figures import generate_figures

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def preprocess_and_save_data() -> pd.DataFrame:
    """Load raw data, engineer features, and save processed dataset."""
    logging.info("Loading and validating raw Telco data...")
    raw_df = load_telco_data(RAW_DATA_PATH)
    cleaned_df = clean_telco_data(raw_df)
    
    logging.info("Engineering derived features...")
    featured_df = add_derived_features(cleaned_df)
    
    # Drop customerID for modeling
    df = featured_df.drop(columns="customerID")
    
    # Binary encoding
    from sklearn.preprocessing import LabelEncoder
    from src.preprocessing import BINARY_COLUMNS, MULTI_CATEGORY_COLUMNS
    
    label_encoder = LabelEncoder()
    # Explicitly include Churn target in binary encoding to match notebook structure
    binary_cols_to_encode = BINARY_COLUMNS + ["Churn"]
    for col in binary_cols_to_encode:
        if col in df.columns:
            df[col] = label_encoder.fit_transform(df[col].astype(str))
        
    # Multi-category encoding using get_dummies to match notebooks
    df = pd.get_dummies(df, columns=MULTI_CATEGORY_COLUMNS, drop_first=True)
    
    # Scale numeric columns
    from sklearn.preprocessing import StandardScaler
    scaling_columns = ["tenure", "MonthlyCharges", "TotalCharges"]
    standard_scaler = StandardScaler()
    df[scaling_columns] = standard_scaler.fit_transform(df[scaling_columns])
    
    logging.info(f"Saving preprocessed dataset to {PROCESSED_DATA_PATH}...")
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    return df

def train_and_save_models(processed_df: pd.DataFrame) -> None:
    """Train classification and regression models and save their artifacts."""
    logging.info("Training churn classification model (SVM)...")
    
    # Classification split
    features = processed_df.drop(columns="Churn").astype(float)
    target = processed_df["Churn"]
    x_train, _, y_train, _ = train_test_split(
        features,
        target,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    smote = SMOTE(random_state=RANDOM_STATE)
    x_train_smote, y_train_smote = smote.fit_resample(x_train, y_train)
    
    # Tuned SVM
    classifier = SVC(
        C=10,
        kernel="rbf",
        probability=True,
        random_state=RANDOM_STATE,
    )
    classifier.fit(x_train_smote, y_train_smote)
    
    logging.info("Training revenue regression model (SVR)...")
    # Regression split
    regression_leakage = ["MonthlyCharges", "Churn", "AvgMonthlySpend", "ContractValue"]
    reg_features = processed_df.drop(columns=regression_leakage).astype(float)
    reg_target = processed_df["MonthlyCharges"]
    x_reg_train, _, y_reg_train, _ = train_test_split(
        reg_features,
        reg_target,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )
    
    # Tuned SVR
    regressor = SVR(
        C=1,
        epsilon=0.01,
        kernel="rbf"
    )
    regressor.fit(x_reg_train, y_reg_train)
    
    # Save base scaler and encoder
    raw_df = clean_telco_data(load_telco_data(RAW_DATA_PATH))
    artifacts = fit_standalone_artifacts(raw_df)
    
    # Dump all models
    joblib.dump(classifier, MODELS_DIR / "best_classifier.pkl")
    joblib.dump(regressor, MODELS_DIR / "best_regressor.pkl")
    joblib.dump(artifacts.scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump(artifacts.encoder, MODELS_DIR / "encoder.pkl")
    joblib.dump(list(features.columns), MODELS_DIR / "classification_features.pkl")
    joblib.dump(list(reg_features.columns), MODELS_DIR / "regression_features.pkl")
    
    logging.info(f"Saved all model artifacts to {MODELS_DIR}")

def main():
    """Run the entire end-to-end ML pipeline."""
    ensure_project_directories()
    
    # 1. Preprocess and engineer features
    processed_df = preprocess_and_save_data()
    
    # 2. Train classifier and regressor and save best models
    train_and_save_models(processed_df)
    
    # 3. Generate and save report figures
    logging.info("Generating reports & figures...")
    generate_figures()
    
    logging.info("Pipeline executed successfully!")

if __name__ == "__main__":
    main()
