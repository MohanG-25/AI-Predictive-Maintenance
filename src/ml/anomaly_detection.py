
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "cleaned_ai4i2020.csv"
OUTPUT_DIR = ROOT / "data" / "processed" / "anomaly_results"
MODEL_DIR = ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

CATEGORICAL_FEATURES = ["Type"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


def create_anomaly_pipeline():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    anomaly_model = IsolationForest(
        n_estimators=200,
        contamination=0.02,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("anomaly_detector", anomaly_model)
    ])

    return pipeline


def detect_anomalies():

    print("Loading machine sensor data...")

    df = load_data()

    X = df[FEATURES].copy()

    # Fit the anomaly detector using sensor readings only.
    # Machine failure labels are not used as model inputs.
    model = create_anomaly_pipeline()

    model.fit(X)

    # Isolation Forest: 1 = normal, -1 = anomaly
    predictions = model.predict(X)

    scores = model.decision_function(X)

    results = df.copy()

    results["Anomaly"] = predictions
    results["Anomaly Status"] = results["Anomaly"].map({
        1: "Normal",
        -1: "Anomaly"
    })

    results["Anomaly Score"] = scores

    results.to_csv(
        OUTPUT_DIR / "machine_anomaly_results.csv",
        index=False
    )

    joblib.dump(
        model,
        MODEL_DIR / "anomaly_detection_model.pkl"
    )

    print("\nAnomaly Detection Summary")
    print("-------------------------")

    print(
        results["Anomaly Status"].value_counts()
    )

    print("\nAnomaly count by machine failure label:")

    if "Machine failure" in results.columns:
        print(
            pd.crosstab(
                results["Anomaly Status"],
                results["Machine failure"],
                margins=True
            )
        )

    # Visualise anomaly distribution
    plt.figure(figsize=(8, 5))

    results["Anomaly Status"].value_counts().plot(
        kind="bar"
    )

    plt.title("Machine Anomaly Distribution")
    plt.xlabel("Sensor status")
    plt.ylabel("Number of records")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "anomaly_distribution.png"
    )

    plt.close()

    # Visualise rotational speed and torque
    plt.figure(figsize=(9, 6))

    normal = results[results["Anomaly"] == 1]
    anomalies = results[results["Anomaly"] == -1]

    plt.scatter(
        normal["Rotational speed [rpm]"],
        normal["Torque [Nm]"],
        label="Normal",
        alpha=0.4
    )

    plt.scatter(
        anomalies["Rotational speed [rpm]"],
        anomalies["Torque [Nm]"],
        label="Anomaly",
        alpha=0.8
    )

    plt.title("Machine Anomalies: Rotational Speed vs Torque")
    plt.xlabel("Rotational speed (rpm)")
    plt.ylabel("Torque (Nm)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "sensor_anomalies.png"
    )

    plt.close()

    print("\nAnomaly detection completed!")
    print("Results:", OUTPUT_DIR)
    print("Saved model:", MODEL_DIR / "anomaly_detection_model.pkl")


if __name__ == "__main__":
    detect_anomalies()
