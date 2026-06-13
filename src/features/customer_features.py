from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ORDER_LEVEL_DATA_PATH = Path("data/processed/order_level_features.csv")
CUSTOMER_LEVEL_OUTPUT_PATH = Path("data/processed/customer_level_features.csv")


def get_mode_or_unknown(series: pd.Series) -> str:
    """Return the most frequent non-null value, or unknown if unavailable."""
    clean_series = series.dropna()

    if clean_series.empty:
        return "unknown"

    return str(clean_series.mode().iloc[0])


def build_customer_level_features(order_level_data: pd.DataFrame) -> pd.DataFrame:
    """Create one row per customer using order-level features."""
    data = order_level_data.copy()

    date_columns = [
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]

    for column in date_columns:
        data[column] = pd.to_datetime(data[column], errors="coerce")

    max_purchase_date = data["order_purchase_timestamp"].max()

    customer_features = (
        data.groupby("customer_unique_id")
        .agg(
            total_orders=("order_id", "nunique"),
            delivered_orders=("is_delivered", "sum"),
            total_spend=("total_payment_value", "sum"),
            avg_order_value=("total_payment_value", "mean"),
            max_order_value=("total_payment_value", "max"),
            total_items=("item_count", "sum"),
            avg_items_per_order=("item_count", "mean"),
            total_freight_value=("total_freight_value", "sum"),
            avg_freight_value=("total_freight_value", "mean"),
            first_purchase_date=("order_purchase_timestamp", "min"),
            last_purchase_date=("order_purchase_timestamp", "max"),
            avg_delivery_days=("delivery_days", "mean"),
            avg_delivery_delay_days=("delivery_delay_days", "mean"),
            late_delivery_rate=("is_late_delivery", "mean"),
            avg_review_score=("review_score", "mean"),
            bad_review_rate=("bad_review", "mean"),
            review_coverage_rate=("has_review_data", "mean"),
            comment_rate=("has_review_comment", "mean"),
            unique_categories_bought=("dominant_product_category", "nunique"),
            dominant_product_category=("dominant_product_category", get_mode_or_unknown),
            dominant_payment_type=("dominant_payment_type", get_mode_or_unknown),
            avg_payment_installments=("max_payment_installments", "mean"),
            customer_city=("customer_city", get_mode_or_unknown),
            customer_state=("customer_state", get_mode_or_unknown),
        )
        .reset_index()
    )

    customer_features["customer_lifetime_days"] = (
        customer_features["last_purchase_date"] - customer_features["first_purchase_date"]
    ).dt.days

    customer_features["recency_days"] = (
        max_purchase_date - customer_features["last_purchase_date"]
    ).dt.days

    customer_features["repeat_purchase_flag"] = np.where(
        customer_features["total_orders"] > 1, 1, 0
    )

    customer_features["delivered_order_rate"] = (
        customer_features["delivered_orders"] / customer_features["total_orders"]
    )

    customer_features["avg_spend_per_item"] = np.where(
        customer_features["total_items"] > 0,
        customer_features["total_spend"] / customer_features["total_items"],
        0,
    )

    numeric_fill_columns = [
        "avg_delivery_days",
        "avg_delivery_delay_days",
        "late_delivery_rate",
        "avg_review_score",
        "bad_review_rate",
        "review_coverage_rate",
        "comment_rate",
        "avg_payment_installments",
        "customer_lifetime_days",
        "recency_days",
        "delivered_order_rate",
        "avg_spend_per_item",
    ]

    for column in numeric_fill_columns:
        customer_features[column] = customer_features[column].fillna(0)

    return customer_features


def main() -> None:
    """Build and save customer-level features."""
    if not ORDER_LEVEL_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing order-level dataset: {ORDER_LEVEL_DATA_PATH}. "
            "Run `uv run python -m src.data.make_dataset` first."
        )

    order_level_data = pd.read_csv(ORDER_LEVEL_DATA_PATH)
    customer_features = build_customer_level_features(order_level_data)

    CUSTOMER_LEVEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    customer_features.to_csv(CUSTOMER_LEVEL_OUTPUT_PATH, index=False)

    print("Customer-level dataset created successfully")
    print(f"Output path: {CUSTOMER_LEVEL_OUTPUT_PATH}")
    print(
        f"Shape: {customer_features.shape[0]:,} rows x "
        f"{customer_features.shape[1]:,} columns"
    )

    print("\nPreview columns:")
    for column in customer_features.columns:
        print(f"  - {column}")

    print("\nRepeat purchase distribution:")
    print(customer_features["repeat_purchase_flag"].value_counts(dropna=False))


if __name__ == "__main__":
    main()