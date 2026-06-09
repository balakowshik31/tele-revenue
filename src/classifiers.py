"""Classification model definitions and tuning helpers."""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.utils import RANDOM_STATE


def classifier_search_spaces() -> dict:
    """Return all required classifiers and focused hyperparameter grids."""
    return {
        "Logistic Regression": (
            LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
            {"model__C": [0.01, 0.1, 1, 10], "model__solver": ["liblinear", "lbfgs"]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "model__max_depth": [3, 5, 10, None],
                "model__min_samples_split": [2, 5, 10],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [5, 10, None],
                "model__min_samples_leaf": [1, 2],
            },
        ),
        "SVM": (
            SVC(random_state=RANDOM_STATE, probability=True),
            {"model__C": [0.1, 1, 10], "model__kernel": ["linear", "rbf"]},
        ),
        "KNN": (
            KNeighborsClassifier(),
            {
                "model__n_neighbors": [3, 5, 7, 9, 11],
                "model__weights": ["uniform", "distance"],
            },
        ),
    }


def build_classifier_search(model, parameter_grid: dict, cv: int = 3) -> GridSearchCV:
    """Build a leakage-safe GridSearchCV pipeline with SMOTE inside each fold."""
    pipeline = Pipeline(
        steps=[("smote", SMOTE(random_state=RANDOM_STATE)), ("model", model)]
    )
    return GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
