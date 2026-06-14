# ProductSense AI

**ProductSense AI** is an end-to-end customer intelligence, product analytics, and MLOps project built on the Brazilian Olist e-commerce dataset. It combines data engineering, exploratory analysis, machine learning, deep learning, recommendation systems, model explainability, forecasting, and monitoring into one portfolio-ready AI/ML system.

The project is designed to answer practical product and business questions:

- Which customers belong to meaningful behavioral segments?
- Which customers are likely to repeat purchase?
- Among returning customers, what future value can they generate?
- Which orders are likely to create a poor customer experience?
- What products should be recommended to customers?
- Can weekly revenue trends be forecasted?
- Which model features are driving business outcomes?
- How can trained models be tracked, summarized, and monitored?

---

## Project Highlights

- Built modular data pipelines for raw data loading, inspection, feature engineering, customer-level aggregation, and model-ready dataset creation.
- Engineered an order-level feature table with **99,441 orders and 48 features** across customer, payment, product, seller, delivery, and review data.
- Engineered a customer-level feature table with **96,096 customers and 30 behavioral features** including spend, recency, repeat purchase, review risk, delivery delay, payment behavior, and category diversity.
- Trained customer segmentation models using **K-Means** and **Gaussian Mixture Models**, selecting a 5-segment K-Means solution using clustering evaluation metrics.
- Built supervised ML and deep learning models for repeat purchase prediction, conditional customer value regression, bad review risk prediction, and revenue forecasting.
- Built a memory-safe recommendation system using popularity, category-aware ranking, item-item co-occurrence, and PyTorch matrix factorization.
- Added SHAP explainability for the bad-review risk model to identify business-readable drivers of poor customer experience.
- Added MLOps-style model registry, monitoring summary, PSI-style drift detection, data-quality reporting, and model performance tracking.

---

## Tech Stack

**Language & Environment**

- Python
- UV
- Jupyter Notebook
- Git / GitHub

**Data & ML**

- Pandas
- NumPy
- scikit-learn
- XGBoost
- LightGBM
- PyTorch
- SHAP
- Joblib

**Visualization & Reporting**

- Matplotlib
- Seaborn
- Plotly
- Markdown reports
- CSV model leaderboards
- PNG reporting artifacts

**MLOps / Monitoring**

- Model registry summary
- Data drift summary
- PSI-style drift scoring
- Data-quality checks
- Serialized model artifacts

---

## Project Structure

```text
productsense-ai/
├── api/
├── app/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   ├── 01_eda_customer_intelligence.ipynb
│   ├── 02_repeat_purchase_modeling.ipynb
│   ├── 03_customer_value_regression.ipynb
│   └── 04_bad_review_prediction.ipynb
├── reports/
│   ├── figures/
│   ├── *.csv
│   ├── *.json
│   └── *.md
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── features/
│   ├── models/
│   ├── monitoring/
│   └── utils/
├── tests/
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## Dataset

This project uses the **Brazilian E-Commerce Public Dataset by Olist**.

Raw tables used:

- Customers
- Orders
- Order items
- Payments
- Reviews
- Products
- Sellers
- Geolocation
- Product category translation

The raw dataset is not committed to GitHub. Place the files under:

```text
data/raw/olist/
```

---

## Data Pipeline

### Raw Data Loading

```bash
uv run python -m src.data.load_data
```

Loads all Olist raw CSV files and validates table shapes.

### Data Inspection

```bash
uv run python -m src.data.inspect_data
```

Profiles schemas, missing values, duplicate rows, and date ranges.

### Order-Level Feature Pipeline

```bash
uv run python -m src.data.make_dataset
```

Creates:

```text
data/processed/order_level_features.csv
```

Final shape:

```text
99,441 rows x 48 columns
```

### Customer-Level Feature Pipeline

```bash
uv run python -m src.features.customer_features
```

Creates:

```text
data/processed/customer_level_features.csv
```

Final shape:

```text
96,096 rows x 30 columns
```

---

## Exploratory Data Analysis

Notebook:

```text
notebooks/01_eda_customer_intelligence.ipynb
```

Generated EDA visuals include:

- Orders over time
- Order status distribution
- Review score distribution
- Bad review distribution
- Delivery delay distribution
- Payment type distribution
- Top product categories
- Customer spend distribution
- Repeat purchase distribution
- Customer segment distribution

Summary report:

```text
reports/eda_summary.md
```

---

## Machine Learning Modules

### 1. Customer Segmentation

Script:

```bash
uv run python -m src.models.train_customer_segmentation
```

Models trained:

- K-Means
- Gaussian Mixture Models

Best model:

```text
K-Means with 5 clusters
Silhouette Score: 0.4493
Davies-Bouldin Score: 1.2436
Calinski-Harabasz Score: 18098.31
```

Outputs:

```text
reports/customer_segmentation_leaderboard.csv
reports/customer_segment_business_profile.csv
reports/customer_segment_interview_summary.md
reports/figures/customer_segment_distribution.png
reports/figures/customer_segments_pca.png
reports/figures/customer_segment_profile.png
```

---

### 2. Repeat Purchase Prediction

Notebook:

```text
notebooks/02_repeat_purchase_modeling.ipynb
```

Business question:

```text
After a customer's first purchase, can we predict whether they are likely to return?
```

Models trained:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- PyTorch MLP

Best model:

```text
Logistic Regression
ROC-AUC: 0.6643
PR-AUC: 0.0611
F1: 0.1189
Lift@Top 5%: 2.7379
```

Interpretation:

The model is useful as a ranking signal for retention targeting. The top 5% of customers ranked by the model contain repeat buyers at about **2.74x** the baseline rate.

---

### 3. Conditional Customer Value Regression

Notebook:

```text
notebooks/03_customer_value_regression.ipynb
```

Business question:

```text
Among customers who return, can we estimate their future customer value?
```

Models trained:

- Ridge Regression
- Random Forest Regressor
- XGBoost Regressor
- LightGBM Regressor
- PyTorch MLP Regressor

Best model:

```text
PyTorch MLP Regressor
MAE: 102.1584
RMSE: 203.4315
Median Absolute Error: 48.6935
R²: 0.1807
```

Interpretation:

This module uses a two-stage customer value strategy:

```text
1. Predict whether a customer will return
2. Estimate future value among likely returning customers
```

---

### 4. Bad Review / Customer Experience Risk Prediction

Notebook:

```text
notebooks/04_bad_review_prediction.ipynb
```

Business question:

```text
Can we predict which orders are likely to create a poor customer experience?
```

Target:

```text
bad_review = 1 if review_score <= 2
```

Models trained:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- PyTorch MLP

Best model:

```text
LightGBM
ROC-AUC: 0.7864
PR-AUC: 0.5484
F1: 0.5477
Precision: 0.6305
Recall: 0.4841
Lift@Top 10%: 4.5721
```

Interpretation:

The top 10% riskiest orders identified by the model contain bad-review cases at **4.57x** the baseline rate.

Leakage-safe design:

The model excludes review score, review comments, review-derived fields, and the target column from the feature set.

---

### 5. Product Recommendation System

Script:

```bash
uv run python -m src.models.train_recommendation_system
```

Business question:

```text
Can we recommend relevant products to customers based on purchase behavior?
```

Models compared:

- Popularity baseline
- Category-aware popularity recommender
- Item-item co-occurrence recommender
- PyTorch matrix factorization

Best model:

```text
Category-aware popularity
Hit Rate@10: 0.5373
MAP@10: 0.1850
NDCG@10: 0.2682
```

Interpretation:

The category-aware model placed the held-out product in the top 10 recommendations for **53.7%** of evaluated customers.

---

### 6. Revenue Forecasting

Script:

```bash
uv run python -m src.models.train_revenue_forecasting
```

Business question:

```text
Can we forecast next-week revenue from historical weekly order trends?
```

Models compared:

- Naive previous-week baseline
- 4-week moving average
- Ridge Regression
- Random Forest Regressor
- XGBoost Regressor
- LightGBM Regressor
- PyTorch MLP Regressor

Best model:

```text
Naive previous-week baseline
MAE: 44,906.1875
RMSE: 63,393.4470
R²: 0.5122
```

Interpretation:

The naive baseline outperformed more complex ML models, which is a valid and important forecasting result. It shows the project benchmarks ML models against simple baselines instead of assuming complexity always wins.

---

## Model Explainability

Script:

```bash
uv run python -m src.evaluation.explain_bad_review_model
```

SHAP was used to explain the LightGBM bad-review risk model.

Model performance:

```text
ROC-AUC: 0.7864
PR-AUC: 0.5484
```

Top SHAP drivers:

```text
delivery_delay_days
item_count
delivery_days
is_delivered
avg_freight_value
estimated_delivery_days
avg_product_weight_g
avg_item_price
total_item_price
total_freight_value
```

Outputs:

```text
reports/bad_review_shap_feature_importance.csv
reports/bad_review_shap_metadata.json
reports/figures/explainability/bad_review_shap_bar.png
reports/figures/explainability/bad_review_shap_beeswarm.png
```

---

## MLOps Monitoring and Model Registry

Script:

```bash
uv run python -m src.monitoring.generate_mlops_summary
```

Generated outputs:

```text
reports/model_registry_summary.csv
reports/model_registry_summary.json
reports/mlops_project_summary.md
reports/monitoring_data_drift_summary.csv
reports/monitoring_data_quality_summary.csv
reports/figures/monitoring/
```

The model registry summarizes:

- Customer segmentation
- Repeat purchase prediction
- Conditional customer value regression
- Bad review risk prediction
- Recommendation system
- Revenue forecasting
- SHAP explainability

Monitoring includes:

- PSI-style drift scoring
- Reference vs current period comparison
- Missing-value percentage
- Unique-count checks
- Data-quality summary

High-drift features identified:

```text
delivery_days
total_freight_value
estimated_delivery_days
```

---

## How to Run the Project

### 1. Create environment

```bash
uv sync
```

### 2. Add raw data

Place Olist CSV files in:

```text
data/raw/olist/
```

### 3. Run data pipelines

```bash
uv run python -m src.data.load_data
uv run python -m src.data.inspect_data
uv run python -m src.data.make_dataset
uv run python -m src.features.customer_features
```

### 4. Run ML modules

```bash
uv run python -m src.models.train_customer_segmentation
uv run python -m src.models.train_recommendation_system
uv run python -m src.models.train_revenue_forecasting
```

Run notebooks:

```text
notebooks/01_eda_customer_intelligence.ipynb
notebooks/02_repeat_purchase_modeling.ipynb
notebooks/03_customer_value_regression.ipynb
notebooks/04_bad_review_prediction.ipynb
```

### 5. Run explainability and monitoring

```bash
uv run python -m src.evaluation.explain_bad_review_model
uv run python -m src.monitoring.generate_mlops_summary
```

---

## Key Results

| Module | Best Model | Main Metric | Result |
|---|---|---:|---:|
| Customer Segmentation | K-Means | Silhouette Score | 0.4493 |
| Repeat Purchase Prediction | Logistic Regression | Lift@Top 5% | 2.7379 |
| Conditional Customer Value Regression | PyTorch MLP | R² | 0.1807 |
| Bad Review Risk Prediction | LightGBM | PR-AUC | 0.5484 |
| Recommendation System | Category-Aware Popularity | Hit Rate@10 | 0.5373 |
| Revenue Forecasting | Naive Previous Week | R² | 0.5122 |
| SHAP Explainability | LightGBM | Top Driver | delivery_delay_days |

---

## Business Impact

ProductSense AI demonstrates how raw e-commerce data can be converted into practical product intelligence:

- Customer segmentation for lifecycle strategy
- Repeat purchase scoring for retention campaigns
- Conditional customer value prediction for prioritization
- Bad-review risk scoring for proactive support
- Recommendation ranking for personalization
- Revenue forecasting for business planning
- SHAP explainability for trust and interpretability
- Monitoring reports for production-readiness

---

## Resume Summary

**ProductSense AI** is an end-to-end AI/ML customer intelligence platform built using Python, Pandas, scikit-learn, XGBoost, LightGBM, PyTorch, SHAP, and MLOps-style monitoring. It includes data pipelines, EDA, customer segmentation, repeat purchase prediction, conditional CLV regression, bad-review risk prediction, recommendation systems, revenue forecasting, model explainability, and drift monitoring on 99K+ e-commerce orders.

---

## Status

Completed:

- Data ingestion
- Data inspection
- Order-level feature pipeline
- Customer-level feature pipeline
- EDA notebook
- Customer segmentation
- Repeat purchase prediction
- Conditional customer value regression
- Bad review risk prediction
- Recommendation system
- Revenue forecasting
- SHAP explainability
- MLOps model registry and monitoring summary

Future extensions:

- FastAPI inference service
- Streamlit dashboard
- Docker deployment
- MLflow experiment tracking
- Evidently AI monitoring report
- Cloud deployment
