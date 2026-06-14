from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER_LEVEL_PATH = Path("data/processed/order_level_features.csv")

REPORT_OUTPUT_DIR = Path("reports")
FIGURE_OUTPUT_DIR = Path("reports/figures/monitoring")

MODEL_METADATA_FILES = {
    "customer_segmentation": Path("reports/customer_segment_business_profile.csv"),
    "repeat_purchase_prediction": Path("reports/repeat_purchase_best_model_metadata.json"),
    "conditional_customer_value_regression": Path("reports/clv_regression_best_model_metadata.json"),
    "bad_review_risk_prediction": Path("reports/bad_review_best_model_metadata.json"),
    "recommendation_system": Path("reports/recommendation_best_model_metadata.json"),
    "revenue_forecasting": Path("reports/revenue_forecast_best_model_metadata.json"),
    "bad_review_explainability": Path("reports/bad_review_shap_metadata.json"),
}

MONITORING_COLUMNS = [
    "total_payment_value",
    "item_count",
    "total_freight_value",
    "delivery_days",
    "estimated_delivery_days",
    "delivery_delay_days",
    "is_late_delivery",
    "review_score",
    "bad_review",
    "payment_count",
    "max_payment_installments",
]


def ensure_dirs() -> None:
    REPORT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def safe_json_load(path: Path) -> dict:
    if not path.exists():
        return {}

    return json.loads(path.read_text(encoding="utf-8"))


def build_model_registry_summary() -> pd.DataFrame:
    rows = []

    repeat_purchase = safe_json_load(MODEL_METADATA_FILES["repeat_purchase_prediction"])
    if repeat_purchase:
        rows.append(
            {
                "module": "Repeat Purchase Prediction",
                "task_type": "Binary classification",
                "selected_model": repeat_purchase.get("selected_model"),
                "primary_metric": "PR-AUC",
                "primary_metric_value": repeat_purchase.get("pr_auc"),
                "secondary_metric": "Lift@Top 5%",
                "secondary_metric_value": repeat_purchase.get("lift_at_top_5_percent"),
                "business_use_case": "Identify customers likely to return for retention campaigns.",
            }
        )

    clv = safe_json_load(MODEL_METADATA_FILES["conditional_customer_value_regression"])
    if clv:
        rows.append(
            {
                "module": "Conditional Customer Value Regression",
                "task_type": "Regression",
                "selected_model": clv.get("selected_model"),
                "primary_metric": "MAE",
                "primary_metric_value": clv.get("mae"),
                "secondary_metric": "R2",
                "secondary_metric_value": clv.get("r2"),
                "business_use_case": "Estimate future value among returning customers.",
            }
        )

    bad_review = safe_json_load(MODEL_METADATA_FILES["bad_review_risk_prediction"])
    if bad_review:
        rows.append(
            {
                "module": "Bad Review Risk Prediction",
                "task_type": "Binary classification",
                "selected_model": bad_review.get("selected_model"),
                "primary_metric": "PR-AUC",
                "primary_metric_value": bad_review.get("pr_auc"),
                "secondary_metric": "Lift@Top 10%",
                "secondary_metric_value": bad_review.get("lift_at_top_10_percent"),
                "business_use_case": "Predict poor customer experience risk for proactive support.",
            }
        )

    recommendation = safe_json_load(MODEL_METADATA_FILES["recommendation_system"])
    if recommendation:
        rows.append(
            {
                "module": "Recommendation System",
                "task_type": "Ranking / recommendation",
                "selected_model": recommendation.get("selected_model"),
                "primary_metric": "Hit Rate@10",
                "primary_metric_value": recommendation.get("hit_rate_at_10"),
                "secondary_metric": "NDCG@10",
                "secondary_metric_value": recommendation.get("ndcg_at_10"),
                "business_use_case": "Recommend relevant products for personalization and cross-sell.",
            }
        )

    forecasting = safe_json_load(MODEL_METADATA_FILES["revenue_forecasting"])
    if forecasting:
        rows.append(
            {
                "module": "Revenue Forecasting",
                "task_type": "Time-series forecasting",
                "selected_model": forecasting.get("selected_model"),
                "primary_metric": "MAE",
                "primary_metric_value": forecasting.get("mae"),
                "secondary_metric": "R2",
                "secondary_metric_value": forecasting.get("r2"),
                "business_use_case": "Forecast weekly revenue trends for planning and demand monitoring.",
            }
        )

    shap_metadata = safe_json_load(MODEL_METADATA_FILES["bad_review_explainability"])
    if shap_metadata:
        top_feature = None
        top_features = shap_metadata.get("top_10_shap_features", [])
        if top_features:
            top_feature = top_features[0].get("feature")

        rows.append(
            {
                "module": "Bad Review SHAP Explainability",
                "task_type": "Model explainability",
                "selected_model": shap_metadata.get("explained_model"),
                "primary_metric": "Explained PR-AUC",
                "primary_metric_value": shap_metadata.get("pr_auc"),
                "secondary_metric": "Top SHAP Driver",
                "secondary_metric_value": top_feature,
                "business_use_case": "Explain customer experience risk drivers in business-readable terms.",
            }
        )

    segmentation_profile_path = MODEL_METADATA_FILES["customer_segmentation"]
    if segmentation_profile_path.exists():
        profile = pd.read_csv(segmentation_profile_path)
        rows.append(
            {
                "module": "Customer Segmentation",
                "task_type": "Unsupervised learning",
                "selected_model": "kmeans",
                "primary_metric": "Segments",
                "primary_metric_value": profile["customer_segment"].nunique(),
                "secondary_metric": "Customers Profiled",
                "secondary_metric_value": int(profile["customer_count"].sum()),
                "business_use_case": "Group customers into actionable behavioral segments.",
            }
        )

    registry = pd.DataFrame(rows)

    registry_path = REPORT_OUTPUT_DIR / "model_registry_summary.csv"
    registry_json_path = REPORT_OUTPUT_DIR / "model_registry_summary.json"

    registry.to_csv(registry_path, index=False)
    registry_json_path.write_text(
        json.dumps(registry.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )

    return registry


def save_model_registry_figure(registry: pd.DataFrame) -> None:
    numeric_registry = registry.copy()
    numeric_registry["primary_metric_numeric"] = pd.to_numeric(
        numeric_registry["primary_metric_value"],
        errors="coerce",
    )

    plot_data = numeric_registry.dropna(subset=["primary_metric_numeric"]).copy()

    if plot_data.empty:
        return

    plt.figure(figsize=(11, 5))
    plt.bar(plot_data["module"], plot_data["primary_metric_numeric"])
    plt.title("Model Registry Primary Metric Overview")
    plt.xlabel("Module")
    plt.ylabel("Primary metric value")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "model_registry_primary_metrics.png", dpi=150)
    plt.close()


def calculate_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    current = pd.to_numeric(current, errors="coerce").dropna()

    if reference.empty or current.empty:
        return 0.0

    if reference.nunique() <= 1 or current.nunique() <= 1:
        return 0.0

    quantiles = np.linspace(0, 1, bins + 1)
    breakpoints = np.unique(reference.quantile(quantiles).to_numpy())

    if len(breakpoints) <= 2:
        breakpoints = np.linspace(reference.min(), reference.max(), bins + 1)

    if len(np.unique(breakpoints)) <= 2:
        return 0.0

    reference_counts = pd.cut(reference, bins=breakpoints, include_lowest=True).value_counts(sort=False)
    current_counts = pd.cut(current, bins=breakpoints, include_lowest=True).value_counts(sort=False)

    reference_pct = reference_counts / max(reference_counts.sum(), 1)
    current_pct = current_counts / max(current_counts.sum(), 1)

    epsilon = 1e-6
    psi = ((current_pct - reference_pct) * np.log((current_pct + epsilon) / (reference_pct + epsilon))).sum()

    return float(psi)


def psi_severity(psi: float) -> str:
    if psi < 0.1:
        return "low"
    if psi < 0.25:
        return "moderate"
    return "high"


def build_monitoring_reports() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not ORDER_LEVEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing processed order-level dataset: {ORDER_LEVEL_PATH}. "
            "Run src.data.make_dataset first."
        )

    data = pd.read_csv(ORDER_LEVEL_PATH)

    data["order_purchase_timestamp"] = pd.to_datetime(
        data["order_purchase_timestamp"],
        errors="coerce",
    )

    data = data.dropna(subset=["order_purchase_timestamp"]).sort_values("order_purchase_timestamp")

    split_index = int(len(data) * 0.7)

    reference = data.iloc[:split_index].copy()
    current = data.iloc[split_index:].copy()

    drift_rows = []

    for column in MONITORING_COLUMNS:
        if column not in data.columns:
            continue

        ref_series = pd.to_numeric(reference[column], errors="coerce")
        cur_series = pd.to_numeric(current[column], errors="coerce")

        psi = calculate_psi(ref_series, cur_series)

        drift_rows.append(
            {
                "feature": column,
                "reference_mean": ref_series.mean(),
                "current_mean": cur_series.mean(),
                "mean_change_pct": (
                    ((cur_series.mean() - ref_series.mean()) / ref_series.mean()) * 100
                    if ref_series.mean() not in [0, np.nan] and not pd.isna(ref_series.mean())
                    else 0
                ),
                "reference_missing_pct": ref_series.isna().mean() * 100,
                "current_missing_pct": cur_series.isna().mean() * 100,
                "psi": psi,
                "drift_severity": psi_severity(psi),
            }
        )

    drift_summary = pd.DataFrame(drift_rows).sort_values("psi", ascending=False)

    quality_rows = []

    for column in data.columns:
        missing_pct = data[column].isna().mean() * 100
        unique_count = data[column].nunique(dropna=True)

        quality_rows.append(
            {
                "column": column,
                "missing_pct": missing_pct,
                "unique_count": unique_count,
                "dtype": str(data[column].dtype),
            }
        )

    quality_summary = pd.DataFrame(quality_rows).sort_values("missing_pct", ascending=False)

    drift_path = REPORT_OUTPUT_DIR / "monitoring_data_drift_summary.csv"
    quality_path = REPORT_OUTPUT_DIR / "monitoring_data_quality_summary.csv"

    drift_summary.to_csv(drift_path, index=False)
    quality_summary.to_csv(quality_path, index=False)

    return drift_summary, quality_summary


def save_monitoring_figures(drift_summary: pd.DataFrame, quality_summary: pd.DataFrame) -> None:
    top_drift = drift_summary.head(10).copy()

    plt.figure(figsize=(10, 5))
    plt.barh(top_drift["feature"][::-1], top_drift["psi"][::-1])
    plt.title("Top Data Drift Features by PSI")
    plt.xlabel("PSI")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "top_data_drift_features.png", dpi=150)
    plt.close()

    top_missing = quality_summary.head(15).copy()

    plt.figure(figsize=(10, 6))
    plt.barh(top_missing["column"][::-1], top_missing["missing_pct"][::-1])
    plt.title("Top Columns by Missing Percentage")
    plt.xlabel("Missing percentage")
    plt.ylabel("Column")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "data_quality_missing_values.png", dpi=150)
    plt.close()


def build_markdown_summary(registry: pd.DataFrame, drift_summary: pd.DataFrame) -> None:
    summary_path = REPORT_OUTPUT_DIR / "mlops_project_summary.md"

    high_or_moderate_drift = drift_summary[
        drift_summary["drift_severity"].isin(["moderate", "high"])
    ]

    lines = [
        "# ProductSense AI MLOps Summary",
        "",
        "## Model registry",
        "",
        "| Module | Task Type | Selected Model | Primary Metric | Value | Business Use Case |",
        "|---|---|---|---|---:|---|",
    ]

    for row in registry.itertuples(index=False):
        lines.append(
            f"| {row.module} | {row.task_type} | {row.selected_model} | "
            f"{row.primary_metric} | {row.primary_metric_value} | {row.business_use_case} |"
        )

    lines.extend(
        [
            "",
            "## Monitoring summary",
            "",
            f"- Drift features monitored: {len(drift_summary)}",
            f"- Moderate/high drift features: {len(high_or_moderate_drift)}",
            "- Drift is measured using a PSI-style score between the reference period and current period.",
            "- Data quality is tracked using missing-value percentage, unique counts, and dtype checks.",
            "",
            "## Operational interpretation",
            "",
            "- The model registry summarizes the best model selected for each business use case.",
            "- Monitoring outputs help detect shifts in payment, delivery, review, and order-value distributions.",
            "- SHAP explainability connects model predictions to business-readable risk drivers.",
            "- Forecasting includes baseline comparison so the project does not assume ML always beats simple heuristics.",
            "",
        ]
    )

    if not high_or_moderate_drift.empty:
        lines.extend(
            [
                "## Features requiring monitoring attention",
                "",
                "| Feature | PSI | Severity |",
                "|---|---:|---|",
            ]
        )

        for row in high_or_moderate_drift.itertuples(index=False):
            lines.append(f"| {row.feature} | {row.psi:.4f} | {row.drift_severity} |")

    summary_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()

    registry = build_model_registry_summary()
    save_model_registry_figure(registry)

    drift_summary, quality_summary = build_monitoring_reports()
    save_monitoring_figures(drift_summary, quality_summary)

    build_markdown_summary(registry, drift_summary)

    print("MLOps monitoring summary created successfully")

    print("\nModel registry:")
    print(registry.to_string(index=False))

    print("\nTop drift features:")
    print(drift_summary.head(10).to_string(index=False))

    print("\nSaved outputs:")
    print(f"  - {REPORT_OUTPUT_DIR / 'model_registry_summary.csv'}")
    print(f"  - {REPORT_OUTPUT_DIR / 'model_registry_summary.json'}")
    print(f"  - {REPORT_OUTPUT_DIR / 'monitoring_data_drift_summary.csv'}")
    print(f"  - {REPORT_OUTPUT_DIR / 'monitoring_data_quality_summary.csv'}")
    print(f"  - {REPORT_OUTPUT_DIR / 'mlops_project_summary.md'}")
    print(f"  - {FIGURE_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
