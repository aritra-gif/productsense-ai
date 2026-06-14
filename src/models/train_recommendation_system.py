from __future__ import annotations

import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

RAW_DATA_DIR = Path("data/raw/olist")
REPORT_OUTPUT_DIR = Path("reports")
FIGURE_OUTPUT_DIR = Path("reports/figures/recommendation")
MODEL_OUTPUT_DIR = Path("models/recommendation")

TOP_N_PRODUCTS = 500
MAX_EVAL_CUSTOMERS = 2000
RANDOM_SEED = 42
TOP_K = 10


def ensure_dirs() -> None:
    REPORT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required_files = {
        "orders": RAW_DATA_DIR / "olist_orders_dataset.csv",
        "customers": RAW_DATA_DIR / "olist_customers_dataset.csv",
        "order_items": RAW_DATA_DIR / "olist_order_items_dataset.csv",
        "products": RAW_DATA_DIR / "olist_products_dataset.csv",
        "category_translation": RAW_DATA_DIR / "product_category_name_translation.csv",
    }

    missing = [str(path) for path in required_files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing raw Olist files:\n" + "\n".join(missing)
        )

    orders = pd.read_csv(required_files["orders"])
    customers = pd.read_csv(required_files["customers"])
    order_items = pd.read_csv(required_files["order_items"])
    products = pd.read_csv(required_files["products"])
    category_translation = pd.read_csv(required_files["category_translation"])

    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"],
        errors="coerce",
    )

    print("Loaded recommendation tables")
    print(f"orders: {orders.shape}")
    print(f"customers: {customers.shape}")
    print(f"order_items: {order_items.shape}")
    print(f"products: {products.shape}")
    print(f"category_translation: {category_translation.shape}")

    return orders, customers, order_items, products, category_translation


def build_interactions(
    orders: pd.DataFrame,
    customers: pd.DataFrame,
    order_items: pd.DataFrame,
    products: pd.DataFrame,
    category_translation: pd.DataFrame,
) -> pd.DataFrame:
    interactions = (
        order_items
        .merge(
            orders[["order_id", "customer_id", "order_purchase_timestamp", "order_status"]],
            on="order_id",
            how="left",
        )
        .merge(
            customers[["customer_id", "customer_unique_id", "customer_state"]],
            on="customer_id",
            how="left",
        )
        .merge(
            products[["product_id", "product_category_name"]],
            on="product_id",
            how="left",
        )
        .merge(category_translation, on="product_category_name", how="left")
    )

    interactions["product_category_name_english"] = interactions[
        "product_category_name_english"
    ].fillna(interactions["product_category_name"].fillna("unknown"))

    interactions = interactions.dropna(
        subset=["customer_unique_id", "product_id", "order_purchase_timestamp"]
    )

    interactions = interactions[
        interactions["order_status"].isin(
            ["delivered", "shipped", "invoiced", "processing", "approved"]
        )
    ].copy()

    top_products = (
        interactions["product_id"]
        .value_counts()
        .head(TOP_N_PRODUCTS)
        .index
    )

    filtered_interactions = interactions[
        interactions["product_id"].isin(top_products)
    ].copy()

    interaction_counts = (
        filtered_interactions
        .groupby(["customer_unique_id", "product_id"])
        .agg(
            interaction_count=("order_id", "nunique"),
            last_purchase_date=("order_purchase_timestamp", "max"),
            product_category=("product_category_name_english", "first"),
            customer_state=("customer_state", "first"),
        )
        .reset_index()
    )

    print("\nBuilt filtered customer-product interactions")
    print(f"Filtered interaction rows: {interaction_counts.shape}")
    print(f"Unique customers: {interaction_counts['customer_unique_id'].nunique():,}")
    print(f"Unique products: {interaction_counts['product_id'].nunique():,}")

    return interaction_counts, filtered_interactions


def save_sparsity_figures(interaction_counts: pd.DataFrame) -> None:
    customer_item_counts = interaction_counts.groupby("customer_unique_id")["product_id"].nunique()
    product_customer_counts = interaction_counts.groupby("product_id")["customer_unique_id"].nunique()

    print("\nSparsity summary")
    print(f"Customers with >=2 filtered products: {(customer_item_counts >= 2).sum():,}")
    print(f"Products with >=2 customers: {(product_customer_counts >= 2).sum():,}")

    plt.figure(figsize=(8, 4))
    plt.hist(customer_item_counts.clip(upper=10), bins=10)
    plt.title("Products Purchased per Customer")
    plt.xlabel("Unique products purchased, clipped at 10")
    plt.ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "products_per_customer_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.hist(product_customer_counts.clip(upper=50), bins=40)
    plt.title("Customers per Product")
    plt.xlabel("Unique customers per product, clipped at 50")
    plt.ylabel("Number of products")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "customers_per_product_distribution.png", dpi=150)
    plt.close()


def create_leave_one_out_split(interaction_counts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    customer_item_counts = interaction_counts.groupby("customer_unique_id")["product_id"].nunique()
    eligible_customers = customer_item_counts[customer_item_counts >= 2].index

    eligible_interactions = interaction_counts[
        interaction_counts["customer_unique_id"].isin(eligible_customers)
    ].copy()

    eligible_interactions = eligible_interactions.sort_values(
        ["customer_unique_id", "last_purchase_date"]
    )

    all_eval_customers = eligible_interactions["customer_unique_id"].drop_duplicates().tolist()

    if len(all_eval_customers) > MAX_EVAL_CUSTOMERS:
        rng = np.random.default_rng(RANDOM_SEED)
        selected_eval_customers = rng.choice(
            all_eval_customers,
            size=MAX_EVAL_CUSTOMERS,
            replace=False,
        )
    else:
        selected_eval_customers = all_eval_customers

    eligible_interactions = eligible_interactions[
        eligible_interactions["customer_unique_id"].isin(selected_eval_customers)
    ].copy()

    test_rows = eligible_interactions.groupby("customer_unique_id").tail(1)
    train_rows = eligible_interactions.drop(test_rows.index)

    print("\nLeave-one-out split")
    print(f"Train interactions: {train_rows.shape}")
    print(f"Test interactions: {test_rows.shape}")
    print(f"Evaluation customers: {test_rows['customer_unique_id'].nunique():,}")

    if test_rows.empty or train_rows.empty:
        raise ValueError(
            "Not enough repeat-product customer interactions after filtering. "
            "Try increasing TOP_N_PRODUCTS."
        )

    return train_rows, test_rows


def build_metadata(
    filtered_interactions: pd.DataFrame,
    train_rows: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], dict[str, list[str]], dict[str, list[str]], dict[str, set[str]]]:
    product_metadata = (
        filtered_interactions
        .sort_values("order_purchase_timestamp")
        .groupby("product_id")
        .agg(
            product_category=("product_category_name_english", "first"),
            total_purchases=("order_id", "nunique"),
            unique_customers=("customer_unique_id", "nunique"),
            avg_price=("price", "mean"),
            avg_freight=("freight_value", "mean"),
        )
        .reset_index()
    )

    product_popularity = (
        train_rows
        .groupby("product_id")["customer_unique_id"]
        .nunique()
        .sort_values(ascending=False)
    )
    popular_products = product_popularity.index.tolist()

    top_categories = (
        train_rows
        .groupby("product_category")["customer_unique_id"]
        .nunique()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(10, 6))
    plt.barh(top_categories.head(15).index[::-1], top_categories.head(15).values[::-1])
    plt.title("Top Product Categories in Training Interactions")
    plt.xlabel("Unique customers")
    plt.ylabel("Product category")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "top_recommendation_categories.png", dpi=150)
    plt.close()

    category_product_popularity = (
        train_rows
        .groupby(["product_category", "product_id"])["customer_unique_id"]
        .nunique()
        .reset_index(name="customer_count")
        .sort_values(["product_category", "customer_count"], ascending=[True, False])
    )

    products_by_category = (
        category_product_popularity
        .groupby("product_category")["product_id"]
        .apply(list)
        .to_dict()
    )

    customer_categories = (
        train_rows.groupby("customer_unique_id")["product_category"]
        .apply(lambda values: values.value_counts().index.tolist())
        .to_dict()
    )

    customer_history = train_rows.groupby("customer_unique_id")["product_id"].apply(set).to_dict()

    return (
        product_metadata,
        popular_products,
        products_by_category,
        customer_categories,
        customer_history,
    )


def apk(actual: str, predicted: list[str], k: int = TOP_K) -> float:
    if actual in predicted[:k]:
        rank = predicted[:k].index(actual) + 1
        return 1.0 / rank
    return 0.0


def ndcg_at_k(actual: str, predicted: list[str], k: int = TOP_K) -> float:
    if actual in predicted[:k]:
        rank = predicted[:k].index(actual) + 1
        return 1.0 / np.log2(rank + 1)
    return 0.0


def remove_seen_products(
    customer_id: str,
    candidates: list[str],
    customer_history: dict[str, set[str]],
    k: int = TOP_K,
) -> list[str]:
    seen = customer_history.get(customer_id, set())
    output = []
    added = set()

    for product_id in candidates:
        if product_id not in seen and product_id not in added:
            output.append(product_id)
            added.add(product_id)

        if len(output) >= k:
            break

    return output


def evaluate_recommender(
    recommender_name: str,
    recommendations: dict[str, list[str]],
    test_rows: pd.DataFrame,
    k: int = TOP_K,
) -> dict:
    hits = []
    average_precisions = []
    ndcgs = []

    for row in test_rows.itertuples(index=False):
        customer_id = row.customer_unique_id
        actual_product = row.product_id
        predicted = recommendations.get(customer_id, [])[:k]

        hits.append(int(actual_product in predicted))
        average_precisions.append(apk(actual_product, predicted, k=k))
        ndcgs.append(ndcg_at_k(actual_product, predicted, k=k))

    return {
        "model_name": recommender_name,
        "hit_rate_at_10": float(np.mean(hits)),
        "map_at_10": float(np.mean(average_precisions)),
        "ndcg_at_10": float(np.mean(ndcgs)),
    }


def build_popularity_recommendations(
    test_rows: pd.DataFrame,
    popular_products: list[str],
    customer_history: dict[str, set[str]],
) -> dict[str, list[str]]:
    return {
        customer_id: remove_seen_products(customer_id, popular_products, customer_history, k=TOP_K)
        for customer_id in test_rows["customer_unique_id"].unique()
    }


def build_category_recommendations(
    test_rows: pd.DataFrame,
    popular_products: list[str],
    products_by_category: dict[str, list[str]],
    customer_categories: dict[str, list[str]],
    customer_history: dict[str, set[str]],
) -> dict[str, list[str]]:
    recommendations = {}

    for customer_id in test_rows["customer_unique_id"].unique():
        candidate_products = []

        for category in customer_categories.get(customer_id, []):
            candidate_products.extend(products_by_category.get(category, []))

        candidate_products.extend(popular_products)

        recommendations[customer_id] = remove_seen_products(
            customer_id,
            candidate_products,
            customer_history,
            k=TOP_K,
        )

    return recommendations


def build_cooccurrence_recommendations(
    train_rows: pd.DataFrame,
    test_rows: pd.DataFrame,
    popular_products: list[str],
    customer_history: dict[str, set[str]],
) -> dict[str, list[str]]:
    customer_baskets = train_rows.groupby("customer_unique_id")["product_id"].apply(list)

    cooccurrence = defaultdict(Counter)

    for basket in customer_baskets:
        unique_basket = list(set(basket))

        for source_product in unique_basket:
            for target_product in unique_basket:
                if source_product != target_product:
                    cooccurrence[source_product][target_product] += 1

    print(f"\nCo-occurrence source products: {len(cooccurrence):,}")

    recommendations = {}

    for customer_id in test_rows["customer_unique_id"].unique():
        seen_products = customer_history.get(customer_id, set())

        if not seen_products:
            recommendations[customer_id] = remove_seen_products(
                customer_id,
                popular_products,
                customer_history,
                k=TOP_K,
            )
            continue

        scores = Counter()
        for product_id in seen_products:
            scores.update(cooccurrence.get(product_id, {}))

        candidates = [product_id for product_id, _ in scores.most_common(TOP_K * 10)]
        candidates.extend(popular_products)

        recommendations[customer_id] = remove_seen_products(
            customer_id,
            candidates,
            customer_history,
            k=TOP_K,
        )

    return recommendations


class MatrixFactorization(torch.nn.Module):
    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 16) -> None:
        super().__init__()

        self.user_embedding = torch.nn.Embedding(num_users, embedding_dim)
        self.item_embedding = torch.nn.Embedding(num_items, embedding_dim)
        self.user_bias = torch.nn.Embedding(num_users, 1)
        self.item_bias = torch.nn.Embedding(num_items, 1)

    def forward(self, user_idx: torch.Tensor, item_idx: torch.Tensor) -> torch.Tensor:
        user_vec = self.user_embedding(user_idx)
        item_vec = self.item_embedding(item_idx)

        dot_product = (user_vec * item_vec).sum(dim=1)
        bias = self.user_bias(user_idx).squeeze() + self.item_bias(item_idx).squeeze()

        return dot_product + bias


def train_matrix_factorization(
    train_rows: pd.DataFrame,
) -> tuple[MatrixFactorization, dict[str, int], dict[str, int], dict[int, str], list[str]]:
    user_ids = train_rows["customer_unique_id"].unique().tolist()
    product_ids = train_rows["product_id"].unique().tolist()

    user_to_idx = {user_id: idx for idx, user_id in enumerate(user_ids)}
    product_to_idx = {product_id: idx for idx, product_id in enumerate(product_ids)}
    idx_to_product = {idx: product_id for product_id, idx in product_to_idx.items()}

    positive_users = train_rows["customer_unique_id"].map(user_to_idx).to_numpy()
    positive_items = train_rows["product_id"].map(product_to_idx).to_numpy()

    positive_pairs = set(zip(positive_users.tolist(), positive_items.tolist()))

    rng = np.random.default_rng(RANDOM_SEED)
    negative_users = []
    negative_items = []

    negative_samples_per_positive = 3
    target_negative_count = len(positive_users) * negative_samples_per_positive
    max_attempts = target_negative_count * 5
    attempts = 0

    while len(negative_users) < target_negative_count and attempts < max_attempts:
        user_idx = int(rng.choice(positive_users))
        item_idx = int(rng.integers(0, len(product_ids)))

        if (user_idx, item_idx) not in positive_pairs:
            negative_users.append(user_idx)
            negative_items.append(item_idx)

        attempts += 1

    all_user_tensor = torch.tensor(
        np.concatenate([positive_users, np.array(negative_users)]),
        dtype=torch.long,
    )
    all_item_tensor = torch.tensor(
        np.concatenate([positive_items, np.array(negative_items)]),
        dtype=torch.long,
    )
    all_label_tensor = torch.tensor(
        np.concatenate([np.ones(len(positive_users)), np.zeros(len(negative_users))]),
        dtype=torch.float32,
    )

    print("\nMatrix factorization data")
    print(f"Users: {len(user_ids):,}")
    print(f"Products: {len(product_ids):,}")
    print(f"Positive samples: {len(positive_users):,}")
    print(f"Negative samples: {len(negative_users):,}")
    print(f"Total samples: {len(all_label_tensor):,}")

    model = MatrixFactorization(
        num_users=len(user_ids),
        num_items=len(product_ids),
        embedding_dim=16,
    )

    loss_function = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)

    batch_size = 1024
    epochs = 8
    training_losses = []

    model.train()

    for epoch in range(epochs):
        permutation = torch.randperm(len(all_label_tensor))
        epoch_loss = 0.0

        for start_idx in range(0, len(all_label_tensor), batch_size):
            batch_indices = permutation[start_idx : start_idx + batch_size]

            batch_users = all_user_tensor[batch_indices]
            batch_items = all_item_tensor[batch_indices]
            batch_labels = all_label_tensor[batch_indices]

            optimizer.zero_grad()
            logits = model(batch_users, batch_items)
            loss = loss_function(logits, batch_labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        training_losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {epoch_loss:.4f}")

    plt.figure(figsize=(8, 4))
    plt.plot(range(1, epochs + 1), training_losses, marker="o")
    plt.title("Matrix Factorization Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "matrix_factorization_training_loss.png", dpi=150)
    plt.close()

    return model, user_to_idx, product_to_idx, idx_to_product, product_ids


def build_mf_recommendations(
    model: MatrixFactorization,
    test_rows: pd.DataFrame,
    popular_products: list[str],
    customer_history: dict[str, set[str]],
    user_to_idx: dict[str, int],
    product_to_idx: dict[str, int],
    idx_to_product: dict[int, str],
    product_ids: list[str],
) -> dict[str, list[str]]:
    recommendations = {}

    model.eval()

    for customer_id in test_rows["customer_unique_id"].unique():
        if customer_id not in user_to_idx:
            recommendations[customer_id] = remove_seen_products(
                customer_id,
                popular_products,
                customer_history,
                k=TOP_K,
            )
            continue

        user_idx = user_to_idx[customer_id]

        user_tensor = torch.tensor([user_idx] * len(product_ids), dtype=torch.long)
        item_tensor = torch.tensor(list(range(len(product_ids))), dtype=torch.long)

        with torch.no_grad():
            scores = model(user_tensor, item_tensor).numpy()

        seen_products = customer_history.get(customer_id, set())

        for seen_product in seen_products:
            if seen_product in product_to_idx:
                scores[product_to_idx[seen_product]] = -np.inf

        top_indices = np.argsort(scores)[::-1][: TOP_K * 5]
        candidates = [idx_to_product[idx] for idx in top_indices if np.isfinite(scores[idx])]
        candidates.extend(popular_products)

        recommendations[customer_id] = remove_seen_products(
            customer_id,
            candidates,
            customer_history,
            k=TOP_K,
        )

    return recommendations


def save_leaderboard_figures(leaderboard: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    plt.bar(leaderboard["model_name"], leaderboard["hit_rate_at_10"])
    plt.title("Recommendation Model Comparison")
    plt.xlabel("Model")
    plt.ylabel("Hit Rate@10")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "recommendation_model_comparison_hit_rate.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(leaderboard["model_name"], leaderboard["ndcg_at_10"])
    plt.title("Recommendation NDCG@10 Comparison")
    plt.xlabel("Model")
    plt.ylabel("NDCG@10")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "recommendation_model_comparison_ndcg.png", dpi=150)
    plt.close()


def save_sample_recommendations(
    best_model_name: str,
    recommendation_lookup: dict[str, dict[str, list[str]]],
    test_rows: pd.DataFrame,
    product_metadata: pd.DataFrame,
) -> pd.DataFrame:
    best_recommendations = recommendation_lookup[best_model_name]
    sample_customers = list(test_rows["customer_unique_id"].unique())[:5]

    metadata_lookup = product_metadata.set_index("product_id").to_dict(orient="index")
    sample_rows = []

    for customer_id in sample_customers:
        actual_product = test_rows[test_rows["customer_unique_id"].eq(customer_id)]["product_id"].iloc[0]
        recommended_products = best_recommendations.get(customer_id, [])

        for rank, product_id in enumerate(recommended_products[:TOP_K], start=1):
            metadata = metadata_lookup.get(product_id, {})

            sample_rows.append(
                {
                    "customer_unique_id": customer_id,
                    "rank": rank,
                    "recommended_product_id": product_id,
                    "recommended_category": metadata.get("product_category", "unknown"),
                    "actual_test_product_id": actual_product,
                    "hit": int(product_id == actual_product),
                }
            )

    sample_recommendations = pd.DataFrame(sample_rows)
    sample_recommendations.to_csv(REPORT_OUTPUT_DIR / "sample_recommendations.csv", index=False)

    return sample_recommendations


def main() -> None:
    ensure_dirs()

    orders, customers, order_items, products, category_translation = load_tables()

    interaction_counts, filtered_interactions = build_interactions(
        orders=orders,
        customers=customers,
        order_items=order_items,
        products=products,
        category_translation=category_translation,
    )

    save_sparsity_figures(interaction_counts)

    train_rows, test_rows = create_leave_one_out_split(interaction_counts)

    (
        product_metadata,
        popular_products,
        products_by_category,
        customer_categories,
        customer_history,
    ) = build_metadata(filtered_interactions, train_rows)

    popularity_recommendations = build_popularity_recommendations(
        test_rows=test_rows,
        popular_products=popular_products,
        customer_history=customer_history,
    )

    popularity_metrics = evaluate_recommender(
        recommender_name="popularity_baseline",
        recommendations=popularity_recommendations,
        test_rows=test_rows,
        k=TOP_K,
    )

    category_recommendations = build_category_recommendations(
        test_rows=test_rows,
        popular_products=popular_products,
        products_by_category=products_by_category,
        customer_categories=customer_categories,
        customer_history=customer_history,
    )

    category_metrics = evaluate_recommender(
        recommender_name="category_aware_popularity",
        recommendations=category_recommendations,
        test_rows=test_rows,
        k=TOP_K,
    )

    cooccurrence_recommendations = build_cooccurrence_recommendations(
        train_rows=train_rows,
        test_rows=test_rows,
        popular_products=popular_products,
        customer_history=customer_history,
    )

    cooccurrence_metrics = evaluate_recommender(
        recommender_name="item_item_cooccurrence",
        recommendations=cooccurrence_recommendations,
        test_rows=test_rows,
        k=TOP_K,
    )

    (
        mf_model,
        user_to_idx,
        product_to_idx,
        idx_to_product,
        product_ids,
    ) = train_matrix_factorization(train_rows)

    mf_recommendations = build_mf_recommendations(
        model=mf_model,
        test_rows=test_rows,
        popular_products=popular_products,
        customer_history=customer_history,
        user_to_idx=user_to_idx,
        product_to_idx=product_to_idx,
        idx_to_product=idx_to_product,
        product_ids=product_ids,
    )

    mf_metrics = evaluate_recommender(
        recommender_name="pytorch_matrix_factorization",
        recommendations=mf_recommendations,
        test_rows=test_rows,
        k=TOP_K,
    )

    leaderboard = pd.DataFrame(
        [
            popularity_metrics,
            category_metrics,
            cooccurrence_metrics,
            mf_metrics,
        ]
    )

    leaderboard = leaderboard.sort_values(
        by="hit_rate_at_10",
        ascending=False,
    ).reset_index(drop=True)

    leaderboard["selected"] = False
    leaderboard.loc[0, "selected"] = True

    save_leaderboard_figures(leaderboard)

    recommendation_lookup = {
        "popularity_baseline": popularity_recommendations,
        "category_aware_popularity": category_recommendations,
        "item_item_cooccurrence": cooccurrence_recommendations,
        "pytorch_matrix_factorization": mf_recommendations,
    }

    best_model_name = leaderboard.loc[0, "model_name"]

    sample_recommendations = save_sample_recommendations(
        best_model_name=best_model_name,
        recommendation_lookup=recommendation_lookup,
        test_rows=test_rows,
        product_metadata=product_metadata,
    )

    leaderboard_path = REPORT_OUTPUT_DIR / "recommendation_model_leaderboard.csv"
    metadata_path = REPORT_OUTPUT_DIR / "recommendation_best_model_metadata.json"

    leaderboard.to_csv(leaderboard_path, index=False)

    best_result = leaderboard.iloc[0].to_dict()

    metadata = {
        "selected_model": best_model_name,
        "selection_metric": "hit_rate_at_10",
        "hit_rate_at_10": float(best_result["hit_rate_at_10"]),
        "map_at_10": float(best_result["map_at_10"]),
        "ndcg_at_10": float(best_result["ndcg_at_10"]),
        "evaluation_strategy": "leave_one_out_for_customers_with_at_least_two_filtered_products",
        "top_n_products": TOP_N_PRODUCTS,
        "max_eval_customers": MAX_EVAL_CUSTOMERS,
        "number_of_evaluation_customers": int(test_rows["customer_unique_id"].nunique()),
        "number_of_train_interactions": int(len(train_rows)),
        "number_of_products": int(len(product_ids)),
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    torch.save(mf_model.state_dict(), MODEL_OUTPUT_DIR / "matrix_factorization_model.pt")

    joblib.dump(
        {
            "user_to_idx": user_to_idx,
            "product_to_idx": product_to_idx,
            "idx_to_product": idx_to_product,
            "popular_products": popular_products,
            "products_by_category": products_by_category,
            "product_metadata": product_metadata,
            "top_n_products": TOP_N_PRODUCTS,
        },
        MODEL_OUTPUT_DIR / "recommendation_artifacts.joblib",
    )

    print("\nRecommendation training completed")
    print("\nLeaderboard:")
    print(leaderboard.to_string(index=False))

    print("\nSample recommendations:")
    print(sample_recommendations.head(20).to_string(index=False))

    print("\nSaved outputs:")
    print(f"  - {leaderboard_path}")
    print(f"  - {metadata_path}")
    print(f"  - {REPORT_OUTPUT_DIR / 'sample_recommendations.csv'}")
    print(f"  - {FIGURE_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
