# Regression Report: Monthly Revenue Forecasting

## Objective

The regression task predicts `MonthlyCharges` using the remaining customer features. `Churn` was excluded because it represents a future outcome. `AvgMonthlySpend` and `ContractValue` were also excluded because they are calculated directly from `MonthlyCharges` and would cause target leakage.

## Models Compared

| Model | MAE | MSE | RMSE | R-squared | Adjusted R-squared |
|---|---:|---:|---:|---:|---:|
| SVR | **0.0244** | **0.0010** | **0.0314** | **0.9990** | **0.9990** |
| Ridge | 0.0252 | 0.0011 | 0.0333 | 0.9989 | 0.9989 |
| Linear Regression | 0.0252 | 0.0011 | 0.0333 | 0.9989 | 0.9989 |
| ElasticNet | 0.0252 | 0.0011 | 0.0333 | 0.9989 | 0.9989 |
| Lasso | 0.0252 | 0.0011 | 0.0333 | 0.9989 | 0.9989 |
| Random Forest | 0.0258 | 0.0012 | 0.0349 | 0.9988 | 0.9987 |
| Decision Tree | 0.0282 | 0.0014 | 0.0375 | 0.9986 | 0.9985 |

The values are measured on the standardized target used by the preprocessing notebook.

## Selected Model

The tuned RBF SVR was selected because it achieved the lowest test RMSE and highest adjusted R-squared:

```text
C=1
epsilon=0.01
kernel=rbf
```

Its residual mean was approximately -0.0001 and residual skewness was approximately 0.0193. The residuals were centered close to zero without a strong systematic pattern.

## Pricing Recommendation

Monthly charges are mainly determined by service combinations and contract structure. TeleConnect should avoid broad discounts. High-charge, high-churn groups such as month-to-month fiber customers should receive targeted bundles or contract incentives. Long-term low-risk customers are better suited for add-on recommendations.

See `notebooks/04_regression.ipynb` for tuning grids, actual-versus-predicted plots, residual analysis and coefficient analysis.
