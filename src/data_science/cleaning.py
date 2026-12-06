
import pandas as pd


def inspect_dataset(df):
    """Generate a summary of dataset quality."""

    report = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2), 3
        )
    }

    return report


def clean_dataset(df):
    """Perform basic cleaning without silently changing data."""

    df = df.copy()

    df = df.drop_duplicates()

    df = df.reset_index(drop=True)

    return df


def validate_dataset(df):
    """Validate essential project columns."""

    required_columns = [
        "UDI",
        "Product ID",
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Machine failure"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return True
