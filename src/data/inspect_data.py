from __future__ import annotations

import pandas as pd

from src.data.load_data import load_olist_data


DATE_KEYWORDS = ("date", "timestamp", "time")


def get_possible_date_columns(dataframe: pd.DataFrame) -> list[str]:
    """Return columns that look like date/time columns based on their names."""
    return [
        column
        for column in dataframe.columns
        if any(keyword in column.lower() for keyword in DATE_KEYWORDS)
    ]


def print_basic_profile(table_name: str, dataframe: pd.DataFrame) -> None:
    """Print basic profiling details for a dataframe."""
    print("\n" + "=" * 80)
    print(f"TABLE: {table_name}")
    print("=" * 80)

    rows, columns = dataframe.shape
    print(f"Shape: {rows:,} rows x {columns:,} columns")

    print("\nColumns:")
    for column in dataframe.columns:
        print(f"  - {column}")

    print("\nData types:")
    print(dataframe.dtypes)

    duplicate_rows = dataframe.duplicated().sum()
    print(f"\nDuplicate full rows: {duplicate_rows:,}")

    missing_summary = (
        dataframe.isna()
        .sum()
        .reset_index()
        .rename(columns={"index": "column", 0: "missing_count"})
    )
    missing_summary["missing_pct"] = (
        missing_summary["missing_count"] / len(dataframe) * 100
    ).round(2)

    missing_summary = missing_summary[missing_summary["missing_count"] > 0]
    missing_summary = missing_summary.sort_values(
        by="missing_pct", ascending=False
    )

    if missing_summary.empty:
        print("\nMissing values: No missing values found")
    else:
        print("\nMissing values:")
        print(missing_summary.to_string(index=False))

    possible_date_columns = get_possible_date_columns(dataframe)

    if possible_date_columns:
        print("\nPossible date/time columns:")
        for column in possible_date_columns:
            converted = pd.to_datetime(dataframe[column], errors="coerce")
            valid_dates = converted.dropna()

            if valid_dates.empty:
                print(f"  - {column}: no valid dates found")
            else:
                print(
                    f"  - {column}: "
                    f"min={valid_dates.min()} | max={valid_dates.max()} | "
                    f"invalid_or_missing={converted.isna().sum():,}"
                )


def main() -> None:
    """Load raw Olist data and print inspection profile for every table."""
    dataframes = load_olist_data()

    for table_name, dataframe in dataframes.items():
        print_basic_profile(table_name, dataframe)


if __name__ == "__main__":
    main()