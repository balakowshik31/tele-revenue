# Classification Report: Customer Churn Prediction

## Objective

The classification task predicts whether a TeleConnect customer will churn. The processed dataset was split into 70% training, 15% validation and 15% test sets using stratification. SMOTE was applied only to training data to improve churn detection.

## Models Compared

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | Training Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.77 | 0.55 | 0.71 | 0.62 | 0.84 | 0.13 |
| Decision Tree | 0.73 | 0.50 | 0.70 | 0.58 | 0.75 | 0.04 |
| Random Forest | 0.77 | 0.56 | 0.65 | 0.60 | 0.82 | 1.48 |
| SVM | **0.78** | **0.57** | 0.70 | **0.63** | 0.81 | 5.59 |
| KNN | 0.72 | 0.48 | 0.65 | 0.56 | 0.76 | 0.01 |

## Selected Model

The tuned RBF SVM was selected because it achieved the highest F1-score and accuracy while maintaining strong churn recall. F1-score is the main selection metric because the business needs to detect churners without creating an excessive number of false retention alerts.

The selected tuning parameters were:

```text
C=10
kernel=rbf
probability=True
```

## Interpretation

SHAP analysis identified fiber-optic internet, service count, contract type, tenure and monthly charges as the strongest drivers of churn predictions. The highest-risk observed groups were:

- Month-to-month customers: 42.5% observed churn rate
- Fiber-optic customers: 39.2% observed churn rate
- Electronic-check customers: 42.4% observed churn rate
- Customers with 0-6 months tenure: 55.3% observed churn rate

## Business Impact

Targeting the 100 customers with the highest predicted churn risk reached 59 actual churners in the held-out test sample. Random targeting was expected to reach approximately 27 churners. Under the assignment assumptions, model-based targeting produced an estimated ROI of 4.90 compared with 1.65 for random targeting.

See `notebooks/03_classification.ipynb` and `notebooks/05_interpretation.ipynb` for the complete analysis and plots.
