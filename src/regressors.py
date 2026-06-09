"""Regression model definitions and tuning helpers."""

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.utils import RANDOM_STATE

REGRESSION_LEAKAGE_COLUMNS = [
    "MonthlyCharges",
    "Churn",
    "AvgMonthlySpend",
    "ContractValue",
]


def regressor_search_spaces() -> dict:
    """Return all required regressors and focused hyperparameter grids."""
    return {
        "Linear Regression": (
            LinearRegression(),
            {"fit_intercept": [True, False]},
        ),
        "Ridge": (Ridge(), {"alpha": [0.01, 0.1, 1, 10, 100]}),
        "Lasso": (
            Lasso(max_iter=10000),
            {"alpha": [0.0001, 0.001, 0.01, 0.1, 1]},
        ),
        "ElasticNet": (
            ElasticNet(max_iter=10000),
            {"alpha": [0.0001, 0.001, 0.01, 0.1], "l1_ratio": [0.2, 0.5, 0.8]},
        ),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {
                "max_depth": [3, 5, 8, None],
                "min_samples_split": [2, 10, 20],
                "min_samples_leaf": [1, 5, 10],
            },
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "n_estimators": [100, 200],
                "max_depth": [8, 15, None],
                "min_samples_leaf": [1, 3],
            },
        ),
        "SVR": (
            SVR(),
            {
                "kernel": ["linear", "rbf"],
                "C": [0.1, 1, 10],
                "epsilon": [0.01, 0.1],
            },
        ),
    }


def build_regressor_search(model, parameter_grid: dict, cv: int = 3) -> GridSearchCV:
    """Build a GridSearchCV object optimized for RMSE."""
    return GridSearchCV(
        estimator=model,
        param_grid=parameter_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
    )
