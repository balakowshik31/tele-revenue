# Saved Models

The project stores fitted artifacts in this directory:

| File | Purpose |
|---|---|
| `best_classifier.pkl` | Tuned RBF SVM selected for churn prediction |
| `best_regressor.pkl` | Tuned SVR selected for monthly-charge prediction |
| `scaler.pkl` | Fitted StandardScaler used for numerical preprocessing |
| `encoder.pkl` | Fitted OneHotEncoder used for categorical preprocessing |
| `classification_features.pkl` | Ordered classifier input feature names |
| `regression_features.pkl` | Ordered regressor input feature names |

Regenerate the classification and preprocessing artifacts with:

```bash
python -m src.train_artifacts
```
