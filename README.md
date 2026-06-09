# TeleConnect ML Assignment — Customer Churn Prediction & Revenue Forecasting

End-to-end supervised learning pipeline that predicts customer churn (classification) and forecasts monthly revenue (regression) for a telecom company with 7,000+ customer records.

## Dataset

**Source:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The dataset contains 7,043 customer records with 21 features including demographics, service subscriptions, contract details, and billing information. `Churn` (Yes/No) is the classification target; `MonthlyCharges` is the regression target.

## Installation & Setup

```bash
git clone https://github.com/your-username/teleconnect-ml-assignment.git
cd teleconnect-ml-assignment
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

Download the Telco dataset CSV and place it at:

```
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## How to Run

### 1. Run notebooks in order

```bash
jupyter notebook
```

Open and execute each notebook sequentially:

| Notebook | Purpose |
|---|---|
| `01_EDA.ipynb` | Exploratory Data Analysis |
| `02_preprocessing.ipynb` | Feature Engineering & Preprocessing |
| `03_classification.ipynb` | Churn classification with 5 algorithms |
| `04_regression.ipynb` | Revenue regression with 7 algorithms |
| `05_interpretation.ipynb` | SHAP, PDP, business recommendations |

### 2. Run the automated pipeline

```bash
python main.py
```

This loads raw data, preprocesses, trains the best classifier and regressor, and generates report figures.

### 3. Run unit tests

```bash
PYTHONPATH=. pytest
```

## Results Summary

### Classification — Churn Prediction

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Training Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.77 | 0.55 | 0.71 | 0.62 | 0.84 | 0.13 |
| Decision Tree | 0.73 | 0.50 | 0.70 | 0.58 | 0.75 | 0.04 |
| Random Forest | 0.77 | 0.56 | 0.65 | 0.60 | 0.82 | 1.48 |
| **SVM** | **0.78** | **0.57** | **0.70** | **0.63** | **0.81** | 5.59 |
| KNN | 0.72 | 0.48 | 0.65 | 0.56 | 0.76 | 0.01 |

**Best model:** Tuned RBF SVM (C=10, probability=True) — highest F1-score while maintaining strong recall for churn detection.

### Regression — Revenue Forecasting

| Model | MAE | MSE | RMSE | R² | Adj. R² |
|---|---:|---:|---:|---:|---:|
| **SVR** | **0.0244** | **0.0010** | **0.0314** | **0.9990** | **0.9990** |
| Ridge | 0.0252 | 0.0011 | 0.0333 | 0.9989 | 0.9989 |
| Linear Regression | 0.0252 | 0.0011 | 0.0333 | 0.9989 | 0.9989 |
| ElasticNet | 0.0252 | 0.0011 | 0.0333 | 0.9989 | 0.9989 |
| Lasso | 0.0252 | 0.0011 | 0.0333 | 0.9989 | 0.9989 |
| Random Forest | 0.0258 | 0.0012 | 0.0349 | 0.9988 | 0.9987 |
| Decision Tree | 0.0282 | 0.0014 | 0.0375 | 0.9986 | 0.9985 |

**Best model:** Tuned RBF SVR (C=1, epsilon=0.01) — lowest RMSE and highest adjusted R².

### Key Insight

Month-to-month contract customers with fiber-optic internet and electronic-check payments are the highest churn risk group (42–55% churn rate). Targeting the top 100 at-risk customers with retention offers yields an estimated ROI of **4.90×** compared to **1.65×** for random targeting.

## Project Architecture

```
teleconnect-ml-assignment/
│
├── README.md                        # This file
├── requirements.txt                 # Pinned Python dependencies
├── .gitignore                       # Ignore data/, *.pyc, .venv
├── Dockerfile                       # Containerized build & test
│
├── data/
│   ├── raw/                         # Original Kaggle CSV (not tracked)
│   ├── processed/                   # Cleaned & feature-engineered data
│   └── README.md                    # Data dictionary and source link
│
├── notebooks/
│   ├── 01_EDA.ipynb                 # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb       # Feature Engineering & Preprocessing
│   ├── 03_classification.ipynb      # All 5 classification models
│   ├── 04_regression.ipynb          # All 7 regression models
│   └── 05_interpretation.ipynb      # SHAP, PDP, business recommendations
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Functions to load and validate data
│   ├── preprocessing.py             # Encoding, scaling, feature engineering
│   ├── classifiers.py               # Classification model training & eval
│   ├── regressors.py                # Regression model training & eval
│   ├── evaluation.py                # Metrics, plots, comparison tables
│   ├── generate_figures.py          # Report figure generation
│   ├── train_artifacts.py           # Save best models & preprocessing
│   └── utils.py                     # Helper functions, paths, constants
│
├── models/
│   ├── best_classifier.pkl          # Saved best classification model
│   ├── best_regressor.pkl           # Saved best regression model
│   ├── scaler.pkl                   # Fitted StandardScaler
│   └── encoder.pkl                  # Fitted OneHotEncoder
│
├── reports/
│   ├── figures/                     # All plots and charts (PNG)
│   ├── classification_report.md     # Detailed classification results
│   ├── regression_report.md         # Detailed regression results
│   └── top_100_retention_targets.csv
│
├── tests/
│   ├── test_preprocessing.py        # Unit tests for preprocessing
│   ├── test_evaluation.py           # Unit tests for evaluation metrics
│   └── test_models.py               # Unit tests for model definitions
│
├── main.py                          # End-to-end pipeline script
├── pyproject.toml                   # Project metadata
└── .github/
    └── workflows/ci.yml             # GitHub Actions CI pipeline
```

## Tech Stack

| Library | Version | Purpose |
|---|---|---|
| pandas | 2.1.4 | Data manipulation and analysis |
| numpy | 1.26.2 | Numerical operations |
| scikit-learn | 1.3.2 | ML algorithms, preprocessing, metrics |
| matplotlib | 3.8.2 | Visualizations and plotting |
| seaborn | 0.13.0 | Statistical data visualization |
| shap | 0.44.0 | Model interpretation (SHAP values) |
| imbalanced-learn | 0.11.0 | SMOTE and undersampling for class imbalance |
| jupyter | 1.0.0 | Interactive notebook environment |
| joblib | 1.3.2 | Model persistence (pickle) |
| pytest | 7.4.3 | Unit testing framework |
