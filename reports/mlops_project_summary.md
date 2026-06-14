# ProductSense AI MLOps Summary

## Model registry

| Module | Task Type | Selected Model | Primary Metric | Value | Business Use Case |
|---|---|---|---|---:|---|
| Repeat Purchase Prediction | Binary classification | logistic_regression | PR-AUC | 0.06111450206576775 | Identify customers likely to return for retention campaigns. |
| Conditional Customer Value Regression | Regression | pytorch_mlp_regressor | MAE | 102.15844890596769 | Estimate future value among returning customers. |
| Bad Review Risk Prediction | Binary classification | lightgbm | PR-AUC | 0.5484277031697367 | Predict poor customer experience risk for proactive support. |
| Recommendation System | Ranking / recommendation | category_aware_popularity | Hit Rate@10 | 0.5373134328358209 | Recommend relevant products for personalization and cross-sell. |
| Revenue Forecasting | Time-series forecasting | naive_previous_week | MAE | 44906.1875 | Forecast weekly revenue trends for planning and demand monitoring. |
| Bad Review SHAP Explainability | Model explainability | lightgbm_bad_review_classifier | Explained PR-AUC | 0.5484277031697367 | Explain customer experience risk drivers in business-readable terms. |
| Customer Segmentation | Unsupervised learning | kmeans | Segments | 5.0 | Group customers into actionable behavioral segments. |

## Monitoring summary

- Drift features monitored: 11
- Moderate/high drift features: 3
- Drift is measured using a PSI-style score between the reference period and current period.
- Data quality is tracked using missing-value percentage, unique counts, and dtype checks.

## Operational interpretation

- The model registry summarizes the best model selected for each business use case.
- Monitoring outputs help detect shifts in payment, delivery, review, and order-value distributions.
- SHAP explainability connects model predictions to business-readable risk drivers.
- Forecasting includes baseline comparison so the project does not assume ML always beats simple heuristics.

## Features requiring monitoring attention

| Feature | PSI | Severity |
|---|---:|---|
| delivery_days | 0.3022 | high |
| total_freight_value | 0.2786 | high |
| estimated_delivery_days | 0.2674 | high |