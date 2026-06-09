"""Train and save the final selected model and preprocessing artifacts."""

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from src.data_loader import clean_telco_data, load_telco_data
from src.preprocessing import fit_standalone_artifacts
from src.utils import (
    MODELS_DIR,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    ensure_project_directories,
)


def train_and_save_artifacts() -> None:
    """Train the chosen SVM classifier and save all required artifacts."""
    ensure_project_directories()
    processed = pd.read_csv(PROCESSED_DATA_PATH)
    raw = clean_telco_data(load_telco_data(RAW_DATA_PATH))

    features = processed.drop(columns="Churn").astype(float)
    target = processed["Churn"]
    x_train, _, y_train, _ = train_test_split(
        features,
        target,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    smote = SMOTE(random_state=RANDOM_STATE)
    x_train_smote, y_train_smote = smote.fit_resample(x_train, y_train)

    classifier = SVC(
        C=10,
        kernel="rbf",
        probability=True,
        random_state=RANDOM_STATE,
    )
    classifier.fit(x_train_smote, y_train_smote)

    artifacts = fit_standalone_artifacts(raw)
    joblib.dump(classifier, MODELS_DIR / "best_classifier.pkl")
    joblib.dump(artifacts.scaler, MODELS_DIR / "scaler.pkl")
    joblib.dump(artifacts.encoder, MODELS_DIR / "encoder.pkl")
    joblib.dump(list(features.columns), MODELS_DIR / "classification_features.pkl")

    print(f"Saved model artifacts to {MODELS_DIR}")


if __name__ == "__main__":
    train_and_save_artifacts()
