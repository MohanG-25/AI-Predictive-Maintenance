
from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from src.ml.train import load_data, prepare_features


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "failure_prediction_model.pkl"
OUTPUT_DIR = ROOT / "data" / "processed" / "explainability"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_trained_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run the ML training pipeline first."
        )

    return joblib.load(MODEL_PATH)


def generate_shap_explanations():

    print("Loading dataset and trained model...")

    df = load_data()
    X, y = prepare_features(df)

    pipeline = load_trained_model()

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    # Transform original features using the fitted preprocessing pipeline
    X_transformed = preprocessor.transform(X)

    feature_names = preprocessor.get_feature_names_out()

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=feature_names
    )

    # Use a manageable sample for SHAP analysis
    background = X_transformed.sample(
        n=min(100, len(X_transformed)),
        random_state=42
    )

    sample = X_transformed.sample(
        n=min(200, len(X_transformed)),
        random_state=21
    )

    print("Creating SHAP explainer...")

    explainer = shap.Explainer(model, background)

    shap_values = explainer(sample)

    # Select the positive class (machine failure = 1)
    if shap_values.values.ndim == 3:
        positive_values = shap_values.values[:, :, 1]

        if shap_values.base_values.ndim == 2:
            positive_base_values = shap_values.base_values[:, 1]
        else:
            positive_base_values = shap_values.base_values

        shap_values = shap.Explanation(
            values=positive_values,
            base_values=positive_base_values,
            data=sample.values,
            feature_names=feature_names
        )

    # Global feature importance
    plt.figure()

    shap.plots.beeswarm(
        shap_values,
        max_display=15,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_summary.png",
        bbox_inches="tight"
    )
    plt.close()

    # Explain one individual prediction
    plt.figure()

    shap.plots.waterfall(
        shap_values[0],
        max_display=15,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_individual_prediction.png",
        bbox_inches="tight"
    )
    plt.close()

    print("SHAP analysis completed!")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    generate_shap_explanations()
