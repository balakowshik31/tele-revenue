# Dataset

This project uses the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

The CSV files are intentionally excluded from Git because the assignment requests that `data/` be ignored. Download the original dataset and place it at:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

Running the preprocessing notebook creates:

```text
data/processed/final_processed_telco.csv
```

## Data Dictionary

| Column | Type | Description |
|---|---|---|
| customerID | string | Unique customer identifier |
| gender | categorical | Male or female |
| SeniorCitizen | binary | Whether the customer is a senior citizen |
| Partner | categorical | Whether the customer has a partner |
| Dependents | categorical | Whether the customer has dependents |
| tenure | numeric | Number of months with TeleConnect |
| PhoneService | categorical | Whether phone service is active |
| MultipleLines | categorical | Multiple-line service status |
| InternetService | categorical | DSL, fiber optic, or no internet |
| OnlineSecurity | categorical | Online-security service status |
| OnlineBackup | categorical | Online-backup service status |
| DeviceProtection | categorical | Device-protection service status |
| TechSupport | categorical | Technical-support service status |
| StreamingTV | categorical | Streaming-TV service status |
| StreamingMovies | categorical | Streaming-movie service status |
| Contract | categorical | Month-to-month, one-year, or two-year contract |
| PaperlessBilling | categorical | Whether paperless billing is enabled |
| PaymentMethod | categorical | Customer payment method |
| MonthlyCharges | numeric | Monthly charge and regression target |
| TotalCharges | numeric | Total amount charged to date |
| Churn | binary | Whether the customer churned; classification target |

## Engineered Features

| Feature | Description |
|---|---|
| AvgMonthlySpend | Total charges divided by tenure |
| ServiceCount | Count of active subscribed services |
| ContractDuration | Contract length represented in months |
| ContractValue | Monthly charge multiplied by contract duration |

`AvgMonthlySpend` and `ContractValue` are excluded from regression inputs because they directly use the regression target and would cause target leakage.
