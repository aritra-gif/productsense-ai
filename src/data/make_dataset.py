from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_data import load_olist_data


PROCESSED_DATA_DIR = Path("data/processed")
ORDER_LEVEL_OUTPUT_PATH = PROCESSED_DATA_DIR / "order_level_features.csv"


DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def get_mode_or_unknown(series: pd.Series) -> str:
    """Return the most frequent non-null value, or unknown if unavailable."""
    clean_series = series.dropna()

    if clean_series.empty:
        return "unknown"

    return str(clean_series.mode().iloc[0])


def prepare_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """Clean orders table and create date-based order features."""
    orders = orders.copy()

    for column in DATE_COLUMNS:
        orders[column] = pd.to_datetime(orders[column], errors="coerce")

    orders["purchase_year"] = orders["order_purchase_timestamp"].dt.year
    orders["purchase_month"] = orders["order_purchase_timestamp"].dt.month
    orders["purchase_dayofweek"] = orders["order_purchase_timestamp"].dt.dayofweek
    orders["purchase_hour"] = orders["order_purchase_timestamp"].dt.hour

    orders["delivery_days"] = (
        orders["order_delivered_customer_date"]
        - orders["order_purchase_timestamp"]
    ).dt.days

    orders["estimated_delivery_days"] = (
        orders["order_estimated_delivery_date"]
        - orders["order_purchase_timestamp"]
    ).dt.days

    orders["delivery_delay_days"] = (
        orders["order_delivered_customer_date"]
        - orders["order_estimated_delivery_date"]
    ).dt.days

    orders["is_late_delivery"] = np.where(
        orders["delivery_delay_days"] > 0, 1, 0
    )

    orders["is_delivered"] = np.where(
        orders["order_status"].eq("delivered"), 1, 0
    )

    return orders


def build_item_features(
    order_items: pd.DataFrame,
    products: pd.DataFrame,
    category_translation: pd.DataFrame,
) -> pd.DataFrame:
    """Create order-level item and product features."""
    products = products.copy()

    products = products.merge(
        category_translation,
        on="product_category_name",
        how="left",
    )

    products["product_category_name_english"] = products[
        "product_category_name_english"
    ].fillna("unknown")

    item_product_data = order_items.merge(
        products[
            [
                "product_id",
                "product_category_name_english",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
                "product_photos_qty",
            ]
        ],
        on="product_id",
        how="left",
    )

    item_features = (
        item_product_data.groupby("order_id")
        .agg(
            item_count=("order_item_id", "count"),
            unique_product_count=("product_id", "nunique"),
            unique_seller_count=("seller_id", "nunique"),
            total_item_price=("price", "sum"),
            avg_item_price=("price", "mean"),
            total_freight_value=("freight_value", "sum"),
            avg_freight_value=("freight_value", "mean"),
            dominant_product_category=(
                "product_category_name_english",
                get_mode_or_unknown,
            ),
            unique_category_count=("product_category_name_english", "nunique"),
            avg_product_weight_g=("product_weight_g", "mean"),
            avg_product_photos_qty=("product_photos_qty", "mean"),
        )
        .reset_index()
    )

    return item_features


def build_payment_features(order_payments: pd.DataFrame) -> pd.DataFrame:
    """Create order-level payment features."""
    payment_features = (
        order_payments.groupby("order_id")
        .agg(
            payment_count=("payment_sequential", "count"),
            total_payment_value=("payment_value", "sum"),
            avg_payment_value=("payment_value", "mean"),
            max_payment_installments=("payment_installments", "max"),
            dominant_payment_type=("payment_type", get_mode_or_unknown),
            unique_payment_type_count=("payment_type", "nunique"),
        )
        .reset_index()
    )

    return payment_features


def build_review_features(order_reviews: pd.DataFrame) -> pd.DataFrame:
    """Create order-level review features and bad-review target."""
    reviews = order_reviews.copy()

    reviews["review_comment_message"] = reviews["review_comment_message"].fillna("")
    reviews["review_comment_title"] = reviews["review_comment_title"].fillna("")

    reviews["review_comment_length"] = reviews["review_comment_message"].str.len()
    reviews["has_review_comment"] = np.where(
        reviews["review_comment_length"] > 0, 1, 0
    )

    review_features = (
        reviews.groupby("order_id")
        .agg(
            review_score=("review_score", "mean"),
            min_review_score=("review_score", "min"),
            review_count=("review_id", "count"),
            has_review_comment=("has_review_comment", "max"),
            review_comment_length=("review_comment_length", "mean"),
        )
        .reset_index()
    )

    review_features["bad_review"] = np.where(
        review_features["review_score"] <= 2, 1, 0
    )

    return review_features


def build_order_level_dataset() -> pd.DataFrame:
    """Build one clean order-level dataset from raw Olist tables."""
    data = load_olist_data()

    orders = prepare_orders(data["orders"])

    item_features = build_item_features(
        order_items=data["order_items"],
        products=data["products"],
        category_translation=data["category_translation"],
    )

    payment_features = build_payment_features(data["order_payments"])
    review_features = build_review_features(data["order_reviews"])

    order_level_data = (
        orders.merge(data["customers"], on="customer_id", how="left")
        .merge(item_features, on="order_id", how="left")
        .merge(payment_features, on="order_id", how="left")
        .merge(review_features, on="order_id", how="left")
    )

    order_level_data["has_item_data"] = np.where(
        order_level_data["item_count"].notna(), 1, 0
    )

    order_level_data["has_payment_data"] = np.where(
        order_level_data["total_payment_value"].notna(), 1, 0
    )

    order_level_data["has_review_data"] = np.where(
        order_level_data["review_score"].notna(), 1, 0
    )

    order_level_data["is_delivery_date_missing"] = np.where(
        order_level_data["order_delivered_customer_date"].isna(), 1, 0
    )

    item_numeric_columns = [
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
    ]

    payment_numeric_columns = [
        "payment_count",
        "total_payment_value",
        "avg_payment_value",
        "max_payment_installments",
        "unique_payment_type_count",
    ]

    for column in item_numeric_columns + payment_numeric_columns:
        order_level_data[column] = order_level_data[column].fillna(0)

    order_level_data["dominant_product_category"] = order_level_data[
        "dominant_product_category"
    ].fillna("unknown")

    order_level_data["dominant_payment_type"] = order_level_data[
        "dominant_payment_type"
    ].fillna("unknown")

    review_numeric_columns = [
        "review_count",
        "has_review_comment",
        "review_comment_length",
    ]

    for column in review_numeric_columns:
        order_level_data[column] = order_level_data[column].fillna(0)

    order_level_data["bad_review"] = order_level_data["bad_review"].astype("Int64")

    return order_level_data


def main() -> None:
    """Create and save the order-level processed dataset."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    order_level_data = build_order_level_dataset()
    order_level_data.to_csv(ORDER_LEVEL_OUTPUT_PATH, index=False)

    print("Order-level dataset created successfully")
    print(f"Output path: {ORDER_LEVEL_OUTPUT_PATH}")
    print(f"Shape: {order_level_data.shape[0]:,} rows x {order_level_data.shape[1]:,} columns")

    print("\nPreview columns:")
    for column in order_level_data.columns:
        print(f"  - {column}")


if __name__ == "__main__":
    main()