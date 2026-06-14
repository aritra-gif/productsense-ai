from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ORDER_LEVEL_PATH = Path("data/processed/order_level_features.csv")

REPORT_OUTPUT_DIR = Path("reports")
FIGURE_OUTPUT_DIR = Path("reports/figures/explainability")

RANDOM_SEED = 42
SHAP_SAMPLE_SIZE = 3000

TARGET = "bad_review"

NUMERIC_FEATURES = [
    "purchase_year",
    "purchase_month",
    "purchase_dayofweek",
    "purchase_hour",
    "delivery_days",
    "estimated_delivery_days",
    "delivery_delay_days",
    "is_late_delivery",
    "is_delivered",
    "is_delivery_date_missing",
    "item_count",
    "unique_product_count",
    "unique_seller_count",
    "total_item_price",
    "avg_item_price",
    "total_freight_value",
    "avg_freight_value",
    "unique_category_count",
    "avg_product_weight_g",
    "avg_product_photos_qty",
    "payment_count",
    "total_payment_value",
    "avg_payment_value",
    "max_payment_installments",
    "unique_payment_type_count",
    "has_item_data",
    "has_payment_data",
]

CATEGORICAL_FEATURES = [
    "order_status",
    "customer_state",
    "dominant_product_category",
    "dominant_payment_type",
]

LEAKAGE_COLUMNS_NOT_USED = [
    "review_score",
    "min_review_score",
    "review_count",
    "has_review_comment",
    "review_comment_length",
    "has_review_data",
    "bad_review",
]


def ensure_dirs() -> None:
    REPORT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_modeling_data() -> pd.DataFrame:
    if not ORDER_LEVEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing processed order-level dataset: {ORDER_LEVEL_PATH}. "
            "Run src.data.make_dataset first."
        )

    data = pd.read_csv(ORDER_LEVEL_PATH)

    data = data.dropna(subset=[TARGET]).copy()
    data[TARGET] = data[TARGET].astype(int)

    for column in NUMERIC_FEATURES:
        data[column] = data[column].fillna(0)

    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].fillna("unknown")

    print("Loaded bad review modeling data")
    print(f"Shape: {data.shape}")
    print(f"Bad review rate: {data[TARGET].mean() * 100:.2f}%")

    return data


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    categorical_transformer = preprocessor.named_transformers_["categorical"]
    encoder = categorical_transformer.named_steps["encoder"]

    categorical_names = encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()

    return NUMERIC_FEATURES + categorical_names


def extract_positive_class_shap_values(shap_values: object) -> np.ndarray:
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])

    shap_array = np.asarray(shap_values)

    if shap_array.ndim == 3:
        return shap_array[:, :, 1]

    return shap_array


def main() -> None:
    ensure_dirs()

    data = load_modeling_data()

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X = data[features].copy()
    y = data[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    if hasattr(X_train_processed, "toarray"):
        X_train_processed_dense = X_train_processed.toarray()
        X_test_processed_dense = X_test_processed.toarray()
    else:
        X_train_processed_dense = np.asarray(X_train_processed)
        X_test_processed_dense = np.asarray(X_test_processed)

    feature_names = get_feature_names(preprocessor)

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    model = LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )

    print("\nTraining LightGBM model for SHAP explainability...")
    model.fit(X_train_processed_dense, y_train)

    probabilities = model.predict_proba(X_test_processed_dense)[:, 1]

    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)

    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")

    sample_size = min(SHAP_SAMPLE_SIZE, X_test_processed_dense.shape[0])

    rng = np.random.default_rng(RANDOM_SEED)
    sample_indices = rng.choice(
        X_test_processed_dense.shape[0],
        size=sample_size,
        replace=False,
    )

    X_shap = X_test_processed_dense[sample_indices]
    X_shap_frame = pd.DataFrame(X_shap, columns=feature_names)

    print(f"\nComputing SHAP values on {sample_size:,} test rows...")

    explainer = shap.TreeExplainer(model)
    raw_shap_values = explainer.shap_values(X_shap)
    shap_values = extract_positive_class_shap_values(raw_shap_values)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    shap_importance = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": mean_abs_shap,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    shap_importance_path = REPORT_OUTPUT_DIR / "bad_review_shap_feature_importance.csv"
    shap_importance.to_csv(shap_importance_path, index=False)

    top_features = shap_importance.head(20).copy()

    plt.figure(figsize=(10, 7))
    plt.barh(top_features["feature"][::-1], top_features["mean_abs_shap"][::-1])
    plt.title("Top Bad Review Risk Drivers by SHAP")
    plt.xlabel("Mean absolute SHAP value")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "bad_review_shap_bar.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        X_shap_frame,
        max_display=20,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "bad_review_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    metadata = {
        "explained_model": "lightgbm_bad_review_classifier",
        "target": TARGET,
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "shap_sample_size": int(sample_size),
        "positive_class": "bad_review",
        "excluded_leakage_columns": LEAKAGE_COLUMNS_NOT_USED,
        "top_10_shap_features": shap_importance.head(10).to_dict(orient="records"),
    }

    metadata_path = REPORT_OUTPUT_DIR / "bad_review_shap_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nSHAP explainability completed")
    print("\nTop SHAP features:")
    print(shap_importance.head(20).to_string(index=False))

    print("\nSaved outputs:")
    print(f"  - {shap_importance_path}")
    print(f"  - {metadata_path}")
    print(f"  - {FIGURE_OUTPUT_DIR / 'bad_review_shap_bar.png'}")
    print(f"  - {FIGURE_OUTPUT_DIR / 'bad_review_shap_beeswarm.png'}")


if __name__ == "__main__":
    main()
