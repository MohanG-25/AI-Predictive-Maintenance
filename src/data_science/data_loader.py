
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"


def load_dataset(file_path=DATA_PATH):
    """Load the predictive maintenance dataset."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {file_path}"
        )

    df = pd.read_csv(file_path)

    print("Dataset loaded successfully!")
    print(f"Shape: {df.shape}")

    return df


if __name__ == "__main__":
    df = load_dataset()
    print(df.head())
