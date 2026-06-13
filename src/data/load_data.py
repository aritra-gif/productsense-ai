from pathlib import Path

import pandas as pd


RAW_DATA_DIR = Path("data/raw/olist")

REQUIRED_FILES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def validate_raw_files(raw_data_dir: Path = RAW_DATA_DIR) -> None:
    """Validate that all required raw CSV files are available."""
    missing_files = []

    for file_name in REQUIRED_FILES.values():
        file_path = raw_data_dir / file_name
        if not file_path.exists():
            missing_files.append(str(file_path))

    if missing_files:
        missing = "\n".join(missing_files)
        raise FileNotFoundError(f"Missing required raw data files:\n{missing}")


def load_olist_data(raw_data_dir: Path = RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load all Olist raw CSV files into pandas DataFrames."""
    validate_raw_files(raw_data_dir)

    dataframes = {}

    for table_name, file_name in REQUIRED_FILES.items():
        file_path = raw_data_dir / file_name
        dataframes[table_name] = pd.read_csv(file_path)

    return dataframes


def print_table_shapes(dataframes: dict[str, pd.DataFrame]) -> None:
    """Print the shape of each loaded table."""
    print("\nLoaded Olist tables:")
    print("-" * 50)

    for table_name, dataframe in dataframes.items():
        rows, columns = dataframe.shape
        print(f"{table_name:22s} rows: {rows:8,d} | columns: {columns:3d}")


if __name__ == "__main__":
    olist_data = load_olist_data()
    print_table_shapes(olist_data)