from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


CUSTOMER_FEATURES_PATH = Path("data/processed/customer_level_features.csv")
MODEL_OUTPUT_DIR = Path("models/segmentation")
REPORT_OUTPUT_DIR = Path("reports")
FIGURE_OUTPUT_DIR = Path("reports/figures")

SEGMENTATION_FEATURES = [
    "total_orders",
    "total_spend",
    "avg_order_value",
    "total_items",
    "avg_items_per_order",
    "total_freight_value",
    "avg_freight_value",
    "recency_days",
    "customer_lifetime_days",
    "late_delivery_rate",
    "avg_review_score",
    "bad_review_rate",
    "unique_categories_bought",
    "avg_payment_installments",
    "delivered_order_rate",
    "avg_spend_per_item",
]


def load_customer_features() -> pd.DataFrame:
    """Load customer-level feature dataset."""
    if not CUSTOMER_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Missing customer features file: {CUSTOMER_FEATURES_PATH}. "
            "Run `uv run python -m src.features.customer_features` first."
        )

    return pd.read_csv(CUSTOMER_FEATURES_PATH)


def prepare_segmentation_matrix(
    customer_data: pd.DataFrame,
) -> tuple[pd.DataFrame, StandardScaler]:
    """Select segmentation features and scale them."""
    missing_columns = [
        column for column in SEGMENTATION_FEATURES if column not in customer_data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing segmentation feature columns: {missing_columns}")

    feature_matrix = customer_data[SEGMENTATION_FEATURES].copy()
    feature_matrix = feature_matrix.fillna(0)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_matrix)

    scaled_feature_matrix = pd.DataFrame(
        scaled_features,
        columns=SEGMENTATION_FEATURES,
        index=customer_data.index,
    )

    return scaled_feature_matrix, scaler


def evaluate_clusters(
    feature_matrix: pd.DataFrame,
    labels,
) -> dict[str, float]:
    """Evaluate clustering output using internal clustering metrics."""
    unique_labels = set(labels)

    if len(unique_labels) < 2:
        raise ValueError("At least 2 clusters are required for evaluation.")

    return {
        "silhouette_score": silhouette_score(
            feature_matrix,
            labels,
            sample_size=min(10000, len(feature_matrix)),
            random_state=42,
        ),
        "davies_bouldin_score": davies_bouldin_score(feature_matrix, labels),
        "calinski_harabasz_score": calinski_harabasz_score(feature_matrix, labels),
    }


def train_kmeans_candidates(feature_matrix: pd.DataFrame) -> list[dict]:
    """Train and evaluate K-Means models for multiple cluster counts."""
    results = []

    for cluster_count in range(3, 7):
        model = KMeans(
            n_clusters=cluster_count,
            random_state=42,
            n_init=10,
        )

        labels = model.fit_predict(feature_matrix)
        metrics = evaluate_clusters(feature_matrix, labels)

        results.append(
            {
                "model_name": "kmeans",
                "cluster_count": cluster_count,
                "model": model,
                "labels": labels,
                **metrics,
            }
        )

    return results


def train_gmm_candidates(feature_matrix: pd.DataFrame) -> list[dict]:
    """Train and evaluate Gaussian Mixture Models for multiple cluster counts."""
    results = []

    for cluster_count in range(3, 7):
        model = GaussianMixture(
            n_components=cluster_count,
            random_state=42,
            covariance_type="diag",
        )

        labels = model.fit_predict(feature_matrix)
        metrics = evaluate_clusters(feature_matrix, labels)

        results.append(
            {
                "model_name": "gaussian_mixture",
                "cluster_count": cluster_count,
                "model": model,
                "labels": labels,
                **metrics,
            }
        )

    return results


def select_best_model(results: list[dict]) -> dict:
    """Select best clustering model by highest silhouette score."""
    return max(results, key=lambda result: result["silhouette_score"])


def build_leaderboard(results: list[dict], best_result: dict) -> pd.DataFrame:
    """Create clustering model comparison leaderboard."""
    leaderboard_rows = []

    for result in results:
        leaderboard_rows.append(
            {
                "model_name": result["model_name"],
                "cluster_count": result["cluster_count"],
                "silhouette_score": round(result["silhouette_score"], 4),
                "davies_bouldin_score": round(result["davies_bouldin_score"], 4),
                "calinski_harabasz_score": round(result["calinski_harabasz_score"], 2),
                "selected": result is best_result,
            }
        )

    leaderboard = pd.DataFrame(leaderboard_rows)
    leaderboard = leaderboard.sort_values(
        by="silhouette_score",
        ascending=False,
    )

    return leaderboard


def plot_segment_distribution(segmented_customers: pd.DataFrame) -> None:
    """Save customer segment distribution bar chart."""
    segment_counts = (
        segmented_customers["customer_segment"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(8, 5))
    plt.bar(segment_counts.index.astype(str), segment_counts.values)
    plt.title("Customer Segment Distribution")
    plt.xlabel("Customer Segment")
    plt.ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "customer_segment_distribution.png", dpi=150)
    plt.close()


def plot_segmentation_leaderboard(leaderboard: pd.DataFrame) -> None:
    """Save model leaderboard chart using silhouette score."""
    leaderboard = leaderboard.copy()
    leaderboard["candidate"] = (
        leaderboard["model_name"] + "_k" + leaderboard["cluster_count"].astype(str)
    )

    plt.figure(figsize=(10, 5))
    plt.bar(leaderboard["candidate"], leaderboard["silhouette_score"])
    plt.title("Segmentation Model Leaderboard")
    plt.xlabel("Model Candidate")
    plt.ylabel("Silhouette Score")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "segmentation_model_leaderboard.png", dpi=150)
    plt.close()


def plot_pca_segments(
    feature_matrix: pd.DataFrame,
    segmented_customers: pd.DataFrame,
) -> None:
    """Save 2D PCA scatter plot of customer segments."""
    sample_size = min(10000, len(feature_matrix))

    sampled_features = feature_matrix.sample(
        n=sample_size,
        random_state=42,
    )

    sampled_segments = segmented_customers.loc[
        sampled_features.index,
        "customer_segment",
    ]

    pca = PCA(n_components=2, random_state=42)
    pca_values = pca.fit_transform(sampled_features)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        pca_values[:, 0],
        pca_values[:, 1],
        c=sampled_segments,
        s=8,
        alpha=0.7,
    )
    plt.title("Customer Segments Visualized with PCA")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.colorbar(scatter, label="Customer Segment")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "customer_segments_pca.png", dpi=150)
    plt.close()


def plot_segment_profile(segmented_customers: pd.DataFrame) -> None:
    """Save segment profile chart for key business features."""
    profile_features = [
        "total_spend",
        "avg_order_value",
        "recency_days",
        "late_delivery_rate",
        "avg_review_score",
        "bad_review_rate",
    ]

    segment_profile = (
        segmented_customers.groupby("customer_segment")[profile_features]
        .mean()
        .reset_index()
    )

    normalized_profile = segment_profile.copy()

    for column in profile_features:
        min_value = normalized_profile[column].min()
        max_value = normalized_profile[column].max()

        if max_value == min_value:
            normalized_profile[column] = 0
        else:
            normalized_profile[column] = (
                (normalized_profile[column] - min_value) / (max_value - min_value)
            )

    plt.figure(figsize=(10, 6))

    for _, row in normalized_profile.iterrows():
        plt.plot(
            profile_features,
            row[profile_features],
            marker="o",
            label=f"Segment {int(row['customer_segment'])}",
        )

    plt.title("Normalized Customer Segment Profile")
    plt.xlabel("Business Feature")
    plt.ylabel("Normalized Average Value")
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "customer_segment_profile.png", dpi=150)
    plt.close()


def save_outputs(
    customer_data: pd.DataFrame,
    feature_matrix: pd.DataFrame,
    scaler: StandardScaler,
    results: list[dict],
    best_result: dict,
) -> None:
    """Save model artifacts, reports, and visuals."""
    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    best_model = best_result["model"]
    segment_labels = best_result["labels"]

    segmented_customers = customer_data.copy()
    segmented_customers["customer_segment"] = segment_labels

    leaderboard = build_leaderboard(results, best_result)

    joblib.dump(best_model, MODEL_OUTPUT_DIR / "best_segmentation_model.joblib")
    joblib.dump(scaler, MODEL_OUTPUT_DIR / "segmentation_scaler.joblib")

    leaderboard.to_csv(
        REPORT_OUTPUT_DIR / "customer_segmentation_leaderboard.csv",
        index=False,
    )

    segmented_customers.to_csv(
        REPORT_OUTPUT_DIR / "customer_segments_preview.csv",
        index=False,
    )

    plot_segment_distribution(segmented_customers)
    plot_segmentation_leaderboard(leaderboard)
    plot_pca_segments(feature_matrix, segmented_customers)
    plot_segment_profile(segmented_customers)

    print("Customer segmentation training completed")
    print(f"Best model: {best_result['model_name']}")
    print(f"Best cluster count: {best_result['cluster_count']}")
    print(f"Best silhouette score: {best_result['silhouette_score']:.4f}")
    print(f"Best Davies-Bouldin score: {best_result['davies_bouldin_score']:.4f}")
    print(f"Best Calinski-Harabasz score: {best_result['calinski_harabasz_score']:.2f}")

    print("\nLeaderboard:")
    print(leaderboard.to_string(index=False))

    print("\nSegment distribution:")
    print(segmented_customers["customer_segment"].value_counts().sort_index())

    print("\nSaved figures:")
    print(f"  - {FIGURE_OUTPUT_DIR / 'customer_segment_distribution.png'}")
    print(f"  - {FIGURE_OUTPUT_DIR / 'segmentation_model_leaderboard.png'}")
    print(f"  - {FIGURE_OUTPUT_DIR / 'customer_segments_pca.png'}")
    print(f"  - {FIGURE_OUTPUT_DIR / 'customer_segment_profile.png'}")


def main() -> None:
    """Train customer segmentation candidates and select the best model."""
    customer_data = load_customer_features()
    feature_matrix, scaler = prepare_segmentation_matrix(customer_data)

    results = []
    results.extend(train_kmeans_candidates(feature_matrix))
    results.extend(train_gmm_candidates(feature_matrix))

    best_result = select_best_model(results)

    save_outputs(
        customer_data=customer_data,
        feature_matrix=feature_matrix,
        scaler=scaler,
        results=results,
        best_result=best_result,
    )


if __name__ == "__main__":
    main()