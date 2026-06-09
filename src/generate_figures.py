"""Generate representative report figures from the saved final models."""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split

from src.utils import (
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    ensure_project_directories,
)


def generate_figures() -> None:
    """Create key EDA, classification and regression report figures."""
    ensure_project_directories()
    data = pd.read_csv(PROCESSED_DATA_PATH)
    sns.set_style("whitegrid")

    plt.figure(figsize=(6, 4))
    sns.countplot(data=data, x="Churn", hue="Churn", legend=False)
    plt.title("Customer Churn Distribution")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "churn_distribution.png", dpi=160)
    plt.close()

    classifier = joblib.load(MODELS_DIR / "best_classifier.pkl")
    classifier_features = joblib.load(MODELS_DIR / "classification_features.pkl")
    x_class = data[classifier_features].astype(float)
    y_class = data["Churn"]
    _, x_test, _, y_test = train_test_split(
        x_class,
        y_class,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y_class,
    )
    class_prediction = classifier.predict(x_test)

    ConfusionMatrixDisplay.from_predictions(y_test, class_prediction, cmap="Purples")
    plt.title("Final SVM Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "classification_confusion_matrix.png", dpi=160)
    plt.close()

    RocCurveDisplay.from_estimator(classifier, x_test, y_test)
    plt.title("Final SVM ROC Curve")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "classification_roc_curve.png", dpi=160)
    plt.close()

    regressor = joblib.load(MODELS_DIR / "best_regressor.pkl")
    regression_features = joblib.load(MODELS_DIR / "regression_features.pkl")
    x_reg = data[regression_features]
    y_reg = data["MonthlyCharges"]
    _, x_reg_test, _, y_reg_test = train_test_split(
        x_reg, y_reg, test_size=0.15, random_state=RANDOM_STATE
    )
    reg_prediction = regressor.predict(x_reg_test)
    residuals = y_reg_test - reg_prediction

    plt.figure(figsize=(6, 5))
    plt.scatter(y_reg_test, reg_prediction, alpha=0.35, s=18)
    limits = [min(y_reg_test.min(), reg_prediction.min()), max(y_reg_test.max(), reg_prediction.max())]
    plt.plot(limits, limits, "r--")
    plt.xlabel("Actual MonthlyCharges")
    plt.ylabel("Predicted MonthlyCharges")
    plt.title("Final SVR: Actual vs Predicted")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "regression_actual_vs_predicted.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.histplot(residuals, kde=True, color="teal")
    plt.axvline(0, color="red", linestyle="--")
    plt.title("Final SVR Residual Distribution")
    plt.xlabel("Residual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "regression_residuals.png", dpi=160)
    plt.close()

    print(f"Saved report figures to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_figures()
