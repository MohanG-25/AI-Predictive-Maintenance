
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FAILURE_MODEL_PATH = ROOT / "models" / "failure_prediction_model.pkl"
ANOMALY_MODEL_PATH = ROOT / "models" / "anomaly_detection_model.pkl"

REQUIRED_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]


def load_models():
    if not FAILURE_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Failure prediction model not found. Run: python -m src.ml.train"
        )

    if not ANOMALY_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Anomaly detection model not found. "
            "Run: python -m src.ml.anomaly_detection"
        )

    failure_model = joblib.load(FAILURE_MODEL_PATH)
    anomaly_model = joblib.load(ANOMALY_MODEL_PATH)

    return failure_model, anomaly_model


def validate_sensor_data(sensor_data):
    missing = [
        feature for feature in REQUIRED_FEATURES
        if feature not in sensor_data
    ]

    if missing:
        raise ValueError(f"Missing sensor features: {missing}")

    if sensor_data["Type"] not in ["L", "M", "H"]:
        raise ValueError("Machine Type must be L, M, or H.")

    numeric_features = REQUIRED_FEATURES[1:]

    for feature in numeric_features:
        try:
            value = float(sensor_data[feature])
        except (TypeError, ValueError):
            raise ValueError(f"{feature} must be numeric.")

        if not np.isfinite(value):
            raise ValueError(f"{feature} must be a finite number.")

        sensor_data[feature] = value

    return sensor_data


def predict_machine(sensor_data):
    sensor_data = validate_sensor_data(sensor_data)

    failure_model, anomaly_model = load_models()

    input_df = pd.DataFrame(
        [sensor_data],
        columns=REQUIRED_FEATURES
    )

    # Failure prediction
    predicted_class = int(failure_model.predict(input_df)[0])

    failure_probability = float(
        failure_model.predict_proba(input_df)[0][1]
    )

    # Anomaly detection
    anomaly_input = input_df[
        [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]
    ].copy()

    anomaly_input["Type"] = input_df["Type"]

    anomaly_prediction = int(
        anomaly_model.predict(anomaly_input)[0]
    )

    anomaly_score = float(
        anomaly_model.decision_function(anomaly_input)[0]
    )

    return {
        "prediction": {
            "machine_failure": predicted_class,
            "failure_status": (
                "Failure Risk Detected"
                if predicted_class == 1
                else "No Failure Predicted"
            ),
            "failure_probability": round(failure_probability, 4),
            "failure_probability_percentage": round(
                failure_probability * 100, 2
            )
        },
        "anomaly_detection": {
            "anomaly_detected": anomaly_prediction == -1,
            "anomaly_status": (
                "Anomaly Detected"
                if anomaly_prediction == -1
                else "Normal"
            ),
            "anomaly_score": round(anomaly_score, 4)
        },
        "disclaimer": (
            "These are model-based decision-support results, "
            "not a guarantee of equipment failure."
        )
    }


if __name__ == "__main__":

    # Illustrative test input only; not a real machine reading.
    sample_machine = {
        "Type": "L",
        "Air temperature [K]": 300.5,
        "Process temperature [K]": 310.2,
        "Rotational speed [rpm]": 1400,
        "Torque [Nm]": 45.0,
        "Tool wear [min]": 180
    }

    result = predict_machine(sample_machine)

    print("\nMACHINE INTELLIGENCE RESULT")
    print("=" * 45)

    print("\nFailure Prediction:")
    for key, value in result["prediction"].items():
        print(f"{key}: {value}")

    print("\nAnomaly Detection:")
    for key, value in result["anomaly_detection"].items():
        print(f"{key}: {value}")

    print("\nDisclaimer:")
    print(result["disclaimer"])
