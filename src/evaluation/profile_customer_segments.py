from __future__ import annotations

from pathlib import Path

import pandas as pd


SEGMENTED_CUSTOMERS_PATH = Path("reports/customer_segments_preview.csv")
PROFILE_OUTPUT_PATH = Path("reports/customer_segment_business_profile.csv")
SUMMARY_OUTPUT_PATH = Path("reports/customer_segment_interview_summary.md")


def get_mode_or_unknown(series: pd.Series) -> str:
    """Return most frequent non-null value, or unknown."""
    clean_series = series.dropna()

    if clean_series.empty:
        return "unknown"

    return str(clean_series.mode().iloc[0])


def assign_segment_labels(profile: pd.DataFrame) -> pd.DataFrame:
    """Assign business-readable labels to customer segments."""
    profile = profile.copy()
    profile["business_label"] = "General customer segment"

    high_friction_segment = profile.assign(
        friction_score=profile["avg_bad_review_rate"] + profile["avg_late_delivery_rate"]
    ).sort_values(
        by="friction_score",
        ascending=False,
    ).iloc[0]["customer_segment"]

    repeat_customer_segment = profile.sort_values(
        by=["repeat_purchase_rate", "avg_total_orders"],
        ascending=False,
    ).iloc[0]["customer_segment"]

    high_value_segment = profile.sort_values(
        by="avg_total_spend",
        ascending=False,
    ).iloc[0]["customer_segment"]

    largest_segment = profile.sort_values(
        by="customer_count",
        ascending=False,
    ).iloc[0]["customer_segment"]

    remaining_segments = set(profile["customer_segment"]) - {
        high_friction_segment,
        repeat_customer_segment,
        high_value_segment,
        largest_segment,
    }

    profile.loc[
        profile["customer_segment"].eq(high_friction_segment),
        "business_label",
    ] = "High-friction unhappy customers"

    profile.loc[
        profile["customer_segment"].eq(repeat_customer_segment),
        "business_label",
    ] = "Repeat buyers with category depth"

    profile.loc[
        profile["customer_segment"].eq(high_value_segment),
        "business_label",
    ] = "High-value one-time buyers"

    profile.loc[
        profile["customer_segment"].eq(largest_segment),
        "business_label",
    ] = "Large satisfied one-time customer base"

    for segment in remaining_segments:
        profile.loc[
            profile["customer_segment"].eq(segment),
            "business_label",
        ] = "Mid-value occasional buyers"

    return profile


def build_segment_profile(segmented_customers: pd.DataFrame) -> pd.DataFrame:
    """Create business profile for every customer segment."""
    total_customers = len(segmented_customers)

    profile = (
        segmented_customers.groupby("customer_segment")
        .agg(
            customer_count=("customer_unique_id", "count"),
            avg_total_orders=("total_orders", "mean"),
            repeat_purchase_rate=("repeat_purchase_flag", "mean"),
            avg_total_spend=("total_spend", "mean"),
            median_total_spend=("total_spend", "median"),
            avg_order_value=("avg_order_value", "mean"),
            avg_recency_days=("recency_days", "mean"),
            avg_customer_lifetime_days=("customer_lifetime_days", "mean"),
            avg_review_score=("avg_review_score", "mean"),
            avg_bad_review_rate=("bad_review_rate", "mean"),
            avg_late_delivery_rate=("late_delivery_rate", "mean"),
            avg_unique_categories=("unique_categories_bought", "mean"),
            avg_payment_installments=("avg_payment_installments", "mean"),
            top_product_category=("dominant_product_category", get_mode_or_unknown),
            top_payment_type=("dominant_payment_type", get_mode_or_unknown),
            top_customer_state=("customer_state", get_mode_or_unknown),
        )
        .reset_index()
    )

    profile["customer_share_pct"] = (
        profile["customer_count"] / total_customers * 100
    )

    rounded_columns = [
        "customer_share_pct",
        "avg_total_orders",
        "repeat_purchase_rate",
        "avg_total_spend",
        "median_total_spend",
        "avg_order_value",
        "avg_recency_days",
        "avg_customer_lifetime_days",
        "avg_review_score",
        "avg_bad_review_rate",
        "avg_late_delivery_rate",
        "avg_unique_categories",
        "avg_payment_installments",
    ]

    for column in rounded_columns:
        profile[column] = profile[column].round(3)

    profile = assign_segment_labels(profile)

    profile = profile[
        [
            "customer_segment",
            "business_label",
            "customer_count",
            "customer_share_pct",
            "avg_total_orders",
            "repeat_purchase_rate",
            "avg_total_spend",
            "median_total_spend",
            "avg_order_value",
            "avg_recency_days",
            "avg_customer_lifetime_days",
            "avg_review_score",
            "avg_bad_review_rate",
            "avg_late_delivery_rate",
            "avg_unique_categories",
            "avg_payment_installments",
            "top_product_category",
            "top_payment_type",
            "top_customer_state",
        ]
    ]

    return profile.sort_values(by="customer_segment")


def create_markdown_summary(profile: pd.DataFrame) -> str:
    """Create interview-friendly markdown summary for customer segments."""
    lines = [
        "# Customer Segmentation Business Summary",
        "",
        "The segmentation model grouped customers using order value, frequency, recency, delivery experience, review behavior, category diversity, and payment behavior.",
        "",
        "## Segment overview",
        "",
    ]

    for _, row in profile.iterrows():
        lines.extend(
            [
                f"### Segment {int(row['customer_segment'])}: {row['business_label']}",
                "",
                f"- Customer count: {int(row['customer_count']):,} ({row['customer_share_pct']}%)",
                f"- Average total spend: {row['avg_total_spend']}",
                f"- Average order value: {row['avg_order_value']}",
                f"- Repeat purchase rate: {row['repeat_purchase_rate']}",
                f"- Average recency days: {row['avg_recency_days']}",
                f"- Average review score: {row['avg_review_score']}",
                f"- Bad review rate: {row['avg_bad_review_rate']}",
                f"- Late delivery rate: {row['avg_late_delivery_rate']}",
                f"- Top category: {row['top_product_category']}",
                f"- Top payment type: {row['top_payment_type']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Interview explanation",
            "",
            "I did not stop at cluster IDs. After training multiple clustering candidates and selecting the best model, I profiled every segment using business metrics. This helped translate unsupervised learning output into customer groups that a product, growth, or customer experience team could act on.",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    """Build customer segment business profile and summary."""
    if not SEGMENTED_CUSTOMERS_PATH.exists():
        raise FileNotFoundError(
            f"Missing segmented customers file: {SEGMENTED_CUSTOMERS_PATH}. "
            "Run `uv run python -m src.models.train_customer_segmentation` first."
        )

    segmented_customers = pd.read_csv(SEGMENTED_CUSTOMERS_PATH)
    profile = build_segment_profile(segmented_customers)

    profile.to_csv(PROFILE_OUTPUT_PATH, index=False)

    markdown_summary = create_markdown_summary(profile)
    SUMMARY_OUTPUT_PATH.write_text(markdown_summary, encoding="utf-8")

    print("Customer segment profile created successfully")
    print(f"Profile path: {PROFILE_OUTPUT_PATH}")
    print(f"Summary path: {SUMMARY_OUTPUT_PATH}")

    print("\nSegment profile:")
    print(profile.to_string(index=False))


if __name__ == "__main__":
    main()