from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ORDER_LEVEL_PATH = Path("data/processed/order_level_features.csv")

REPORT_OUTPUT_DIR = Path("reports")
FIGURE_OUTPUT_DIR = Path("reports/figures/forecasting")
MODEL_OUTPUT_DIR = Path("models/forecasting")

RANDOM_SEED = 42
TEST_SIZE_WEEKS = 20


def ensure_dirs() -> None:
    REPORT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_order_data() -> pd.DataFrame:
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

    data = data.dropna(subset=["order_purchase_timestamp"])

    data["total_payment_value"] = data["total_payment_value"].fillna(0)
    data["is_delivered"] = data["is_delivered"].fillna(0)

    print("Loaded order-level dataset")
    print(f"Shape: {data.shape}")

    return data


def build_weekly_revenue(data: pd.DataFrame) -> pd.DataFrame:
    revenue_data = data[
        data["order_status"].isin(["delivered", "shipped", "invoiced", "processing", "approved"])
    ].copy()

    revenue_data["order_week"] = (
        revenue_data["order_purchase_timestamp"]
        .dt.to_period("W")
        .apply(lambda period: period.start_time)
    )

    weekly_revenue = (
        revenue_data.groupby("order_week")
        .agg(
            weekly_revenue=("total_payment_value", "sum"),
            weekly_orders=("order_id", "nunique"),
            avg_order_value=("total_payment_value", "mean"),
            bad_review_rate=("bad_review", "mean"),
            late_delivery_rate=("is_late_delivery", "mean"),
        )
        .reset_index()
        .sort_values("order_week")
    )

    full_weeks = pd.DataFrame(
        {
            "order_week": pd.date_range(
                weekly_revenue["order_week"].min(),
                weekly_revenue["order_week"].max(),
                freq="W-MON",
            )
        }
    )

    weekly_revenue = full_weeks.merge(weekly_revenue, on="order_week", how="left")

    fill_zero_columns = ["weekly_revenue", "weekly_orders", "avg_order_value"]
    weekly_revenue[fill_zero_columns] = weekly_revenue[fill_zero_columns].fillna(0)

    rate_columns = ["bad_review_rate", "late_delivery_rate"]
    weekly_revenue[rate_columns] = weekly_revenue[rate_columns].fillna(0)

    print("\nWeekly revenue table created")
    print(f"Shape: {weekly_revenue.shape}")
    print(f"Date range: {weekly_revenue['order_week'].min()} to {weekly_revenue['order_week'].max()}")

    return weekly_revenue


def create_forecasting_features(weekly_revenue: pd.DataFrame) -> pd.DataFrame:
    data = weekly_revenue.copy()

    data["week_of_year"] = data["order_week"].dt.isocalendar().week.astype(int)
    data["month"] = data["order_week"].dt.month
    data["quarter"] = data["order_week"].dt.quarter
    data["year"] = data["order_week"].dt.year
    data["time_index"] = np.arange(len(data))

    for lag in [1, 2, 3, 4, 8, 12]:
        data[f"revenue_lag_{lag}"] = data["weekly_revenue"].shift(lag)
        data[f"orders_lag_{lag}"] = data["weekly_orders"].shift(lag)

    for window in [4, 8, 12]:
        data[f"revenue_rolling_mean_{window}"] = (
            data["weekly_revenue"].shift(1).rolling(window=window).mean()
        )
        data[f"revenue_rolling_std_{window}"] = (
            data["weekly_revenue"].shift(1).rolling(window=window).std()
        )
        data[f"orders_rolling_mean_{window}"] = (
            data["weekly_orders"].shift(1).rolling(window=window).mean()
        )

    data["target_next_week_revenue"] = data["weekly_revenue"].shift(-1)

    data = data.dropna().reset_index(drop=True)

    print("\nForecasting feature table created")
    print(f"Shape: {data.shape}")

    return data


def save_revenue_figures(weekly_revenue: pd.DataFrame, model_data: pd.DataFrame) -> None:
    plt.figure(figsize=(12, 5))
    plt.plot(weekly_revenue["order_week"], weekly_revenue["weekly_revenue"])
    plt.title("Weekly Revenue Trend")
    plt.xlabel("Week")
    plt.ylabel("Weekly revenue")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "weekly_revenue_trend.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.hist(weekly_revenue["weekly_revenue"], bins=30)
    plt.title("Weekly Revenue Distribution")
    plt.xlabel("Weekly revenue")
    plt.ylabel("Number of weeks")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "weekly_revenue_distribution.png", dpi=150)
    plt.close()

    split_index = len(model_data) - TEST_SIZE_WEEKS

    plt.figure(figsize=(12, 5))
    plt.plot(
        model_data.loc[: split_index - 1, "order_week"],
        model_data.loc[: split_index - 1, "target_next_week_revenue"],
        label="Train",
    )
    plt.plot(
        model_data.loc[split_index:, "order_week"],
        model_data.loc[split_index:, "target_next_week_revenue"],
        label="Test",
    )
    plt.title("Forecasting Train-Test Split")
    plt.xlabel("Week")
    plt.ylabel("Next-week revenue")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "forecast_train_test_split.png", dpi=150)
    plt.close()


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    safe_y_true = np.where(y_true == 0, 1, y_true)
    return float(np.mean(np.abs((y_true - y_pred) / safe_y_true)) * 100)


def evaluate_forecast_model(
    model_name: str,
    y_true: np.ndarray,
    predictions: np.ndarray,
) -> dict:
    predictions = np.clip(predictions, 0, None)

    return {
        "model_name": model_name,
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "mape": mean_absolute_percentage_error(y_true, predictions),
        "r2": float(r2_score(y_true, predictions)),
    }


def train_baselines(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    results = []
    prediction_outputs = {}

    naive_predictions = test_frame["weekly_revenue"].to_numpy()
    y_test = test_frame["target_next_week_revenue"].to_numpy()

    metrics = evaluate_forecast_model(
        model_name="naive_previous_week",
        y_true=y_test,
        predictions=naive_predictions,
    )
    results.append(metrics)
    prediction_outputs["naive_previous_week"] = naive_predictions

    moving_average_predictions = test_frame["revenue_rolling_mean_4"].to_numpy()

    metrics = evaluate_forecast_model(
        model_name="moving_average_4_weeks",
        y_true=y_test,
        predictions=moving_average_predictions,
    )
    results.append(metrics)
    prediction_outputs["moving_average_4_weeks"] = moving_average_predictions

    return results, prediction_outputs


def train_classical_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[list[dict], dict[str, object], dict[str, np.ndarray]]:
    candidate_models = {
        "ridge_regression": Ridge(alpha=1.0),
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "xgboost_regressor": XGBRegressor(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            objective="reg:squarederror",
        ),
        "lightgbm_regressor": LGBMRegressor(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=15,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        ),
    }

    results = []
    trained_models = {}
    prediction_outputs = {}

    for model_name, model in candidate_models.items():
        print(f"Training {model_name}...")

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = evaluate_forecast_model(
            model_name=model_name,
            y_true=y_test.to_numpy(),
            predictions=predictions,
        )

        results.append(metrics)
        trained_models[model_name] = model
        prediction_outputs[model_name] = np.clip(predictions, 0, None)

        print(
            f"{model_name}: "
            f"MAE={metrics['mae']:.2f}, "
            f"RMSE={metrics['rmse']:.2f}, "
            f"MAPE={metrics['mape']:.2f}, "
            f"R2={metrics['r2']:.4f}"
        )

    return results, trained_models, prediction_outputs


class RevenueForecastMLP(torch.nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()

        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 32),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(32, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def train_pytorch_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict, dict[str, object], np.ndarray]:
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()

    X_train_scaled = feature_scaler.fit_transform(X_train)
    X_test_scaled = feature_scaler.transform(X_test)

    y_train_scaled = target_scaler.fit_transform(y_train.to_numpy().reshape(-1, 1))

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)

    model = RevenueForecastMLP(input_dim=X_train_tensor.shape[1])

    loss_function = torch.nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 120
    training_losses = []

    model.train()

    for epoch in range(epochs):
        optimizer.zero_grad()
        predictions = model(X_train_tensor)
        loss = loss_function(predictions, y_train_tensor)
        loss.backward()
        optimizer.step()

        training_losses.append(float(loss.item()))

    model.eval()

    with torch.no_grad():
        scaled_predictions = model(X_test_tensor).numpy()

    predictions = target_scaler.inverse_transform(scaled_predictions).reshape(-1)
    predictions = np.clip(predictions, 0, None)

    metrics = evaluate_forecast_model(
        model_name="pytorch_mlp_regressor",
        y_true=y_test.to_numpy(),
        predictions=predictions,
    )

    plt.figure(figsize=(8, 4))
    plt.plot(range(1, epochs + 1), training_losses)
    plt.title("PyTorch Revenue Forecast Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "revenue_forecast_pytorch_training_loss.png", dpi=150)
    plt.close()

    artifacts = {
        "model": model,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
    }

    return metrics, artifacts, predictions


def save_prediction_figures(
    test_frame: pd.DataFrame,
    y_test: pd.Series,
    best_predictions: np.ndarray,
    best_model_name: str,
) -> None:
    plt.figure(figsize=(12, 5))
    plt.plot(test_frame["order_week"], y_test.to_numpy(), marker="o", label="Actual")
    plt.plot(test_frame["order_week"], best_predictions, marker="o", label="Predicted")
    plt.title(f"Revenue Forecast: Actual vs Predicted ({best_model_name})")
    plt.xlabel("Week")
    plt.ylabel("Next-week revenue")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "revenue_forecast_actual_vs_predicted.png", dpi=150)
    plt.close()

    residuals = y_test.to_numpy() - best_predictions

    plt.figure(figsize=(8, 4))
    plt.hist(residuals, bins=20)
    plt.title(f"Revenue Forecast Residuals ({best_model_name})")
    plt.xlabel("Residual")
    plt.ylabel("Number of weeks")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "revenue_forecast_residual_distribution.png", dpi=150)
    plt.close()


def save_leaderboard_figures(leaderboard: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    plt.bar(leaderboard["model_name"], leaderboard["mae"])
    plt.title("Revenue Forecast Model Comparison")
    plt.xlabel("Model")
    plt.ylabel("MAE")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "revenue_forecast_model_comparison_mae.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(leaderboard["model_name"], leaderboard["rmse"])
    plt.title("Revenue Forecast RMSE Comparison")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURE_OUTPUT_DIR / "revenue_forecast_model_comparison_rmse.png", dpi=150)
    plt.close()


def main() -> None:
    ensure_dirs()

    order_data = load_order_data()
    weekly_revenue = build_weekly_revenue(order_data)
    model_data = create_forecasting_features(weekly_revenue)

    if len(model_data) <= TEST_SIZE_WEEKS + 10:
        raise ValueError("Not enough weekly data for the requested test split.")

    save_revenue_figures(weekly_revenue, model_data)

    feature_columns = [
        "week_of_year",
        "month",
        "quarter",
        "year",
        "time_index",
        "weekly_revenue",
        "weekly_orders",
        "avg_order_value",
        "bad_review_rate",
        "late_delivery_rate",
        "revenue_lag_1",
        "revenue_lag_2",
        "revenue_lag_3",
        "revenue_lag_4",
        "revenue_lag_8",
        "revenue_lag_12",
        "orders_lag_1",
        "orders_lag_2",
        "orders_lag_3",
        "orders_lag_4",
        "orders_lag_8",
        "orders_lag_12",
        "revenue_rolling_mean_4",
        "revenue_rolling_std_4",
        "orders_rolling_mean_4",
        "revenue_rolling_mean_8",
        "revenue_rolling_std_8",
        "orders_rolling_mean_8",
        "revenue_rolling_mean_12",
        "revenue_rolling_std_12",
        "orders_rolling_mean_12",
    ]

    split_index = len(model_data) - TEST_SIZE_WEEKS

    train_frame = model_data.iloc[:split_index].copy()
    test_frame = model_data.iloc[split_index:].copy()

    X_train = train_frame[feature_columns]
    y_train = train_frame["target_next_week_revenue"]

    X_test = test_frame[feature_columns]
    y_test = test_frame["target_next_week_revenue"]

    print("\nForecasting split")
    print(f"Train weeks: {len(train_frame)}")
    print(f"Test weeks: {len(test_frame)}")

    baseline_results, baseline_predictions = train_baselines(train_frame, test_frame)

    classical_results, classical_models, classical_predictions = train_classical_models(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )

    pytorch_metrics, pytorch_artifacts, pytorch_predictions = train_pytorch_model(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )

    results = baseline_results + classical_results + [pytorch_metrics]

    prediction_outputs = {}
    prediction_outputs.update(baseline_predictions)
    prediction_outputs.update(classical_predictions)
    prediction_outputs["pytorch_mlp_regressor"] = pytorch_predictions

    trained_models = {}
    trained_models.update(classical_models)
    trained_models["pytorch_mlp_regressor"] = pytorch_artifacts

    leaderboard = pd.DataFrame(
        [
            {
                "model_name": result["model_name"],
                "mae": round(result["mae"], 4),
                "rmse": round(result["rmse"], 4),
                "mape": round(result["mape"], 4),
                "r2": round(result["r2"], 4),
            }
            for result in results
        ]
    )

    leaderboard = leaderboard.sort_values(by="mae", ascending=True).reset_index(drop=True)
    leaderboard["selected"] = False
    leaderboard.loc[0, "selected"] = True

    best_model_name = leaderboard.loc[0, "model_name"]
    best_predictions = prediction_outputs[best_model_name]

    save_leaderboard_figures(leaderboard)
    save_prediction_figures(test_frame, y_test, best_predictions, best_model_name)

    leaderboard_path = REPORT_OUTPUT_DIR / "revenue_forecast_model_leaderboard.csv"
    metadata_path = REPORT_OUTPUT_DIR / "revenue_forecast_best_model_metadata.json"
    predictions_path = REPORT_OUTPUT_DIR / "revenue_forecast_test_predictions.csv"

    leaderboard.to_csv(leaderboard_path, index=False)

    prediction_frame = pd.DataFrame(
        {
            "order_week": test_frame["order_week"],
            "actual_next_week_revenue": y_test.to_numpy(),
            "predicted_next_week_revenue": best_predictions,
            "residual": y_test.to_numpy() - best_predictions,
        }
    )

    prediction_frame.to_csv(predictions_path, index=False)

    best_result = leaderboard.iloc[0].to_dict()

    metadata = {
        "selected_model": best_model_name,
        "selection_metric": "mae",
        "mae": float(best_result["mae"]),
        "rmse": float(best_result["rmse"]),
        "mape": float(best_result["mape"]),
        "r2": float(best_result["r2"]),
        "forecast_grain": "weekly",
        "target": "next_week_revenue",
        "test_size_weeks": TEST_SIZE_WEEKS,
        "train_weeks": int(len(train_frame)),
        "feature_columns": feature_columns,
    }

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if best_model_name == "pytorch_mlp_regressor":
        torch.save(
            trained_models["pytorch_mlp_regressor"]["model"].state_dict(),
            MODEL_OUTPUT_DIR / "best_revenue_forecast_model.pt",
        )
        joblib.dump(
            {
                "feature_scaler": trained_models["pytorch_mlp_regressor"]["feature_scaler"],
                "target_scaler": trained_models["pytorch_mlp_regressor"]["target_scaler"],
                "feature_columns": feature_columns,
            },
            MODEL_OUTPUT_DIR / "revenue_forecast_preprocessing.joblib",
        )
    elif best_model_name not in ["naive_previous_week", "moving_average_4_weeks"]:
        joblib.dump(
            {
                "model": trained_models[best_model_name],
                "feature_columns": feature_columns,
            },
            MODEL_OUTPUT_DIR / "best_revenue_forecast_model.joblib",
        )

    print("\nRevenue forecasting completed")
    print("\nLeaderboard:")
    print(leaderboard.to_string(index=False))

    print("\nSaved outputs:")
    print(f"  - {leaderboard_path}")
    print(f"  - {metadata_path}")
    print(f"  - {predictions_path}")
    print(f"  - {FIGURE_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
