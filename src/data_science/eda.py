
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "eda"

sns.set_theme(style="whitegrid")


def generate_eda(df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Target distribution
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Machine failure")
    plt.title("Machine Failure Distribution")
    plt.savefig(OUTPUT_DIR / "failure_distribution.png")
    plt.close()

    # Sensor distributions
    sensor_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    df[sensor_columns].hist(
        figsize=(13, 9),
        bins=30
    )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sensor_distributions.png")
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(11, 8))

    numeric_df = df.select_dtypes(include="number")

    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png")
    plt.close()

    # Failure by machine type
    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="Type",
        hue="Machine failure"
    )

    plt.title("Machine Failure by Product Type")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "failure_by_type.png")
    plt.close()

    print(f"EDA charts saved in: {OUTPUT_DIR}")
