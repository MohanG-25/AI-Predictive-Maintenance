
from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay
)

from xgboost import XGBClassifier


# Project paths
ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "cleaned_ai4i2020.csv"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "data" / "processed" / "ml_results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    return df


def prepare_features(df):

    # Only use information available before failure
    feature_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    target_column = "Machine failure"

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    if y.nunique() != 2:
        raise ValueError("Expected a binary Machine failure target.")

    return X, y


def create_preprocessor():

    numeric_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    categorical_features = ["Type"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


def create_models(y_train):

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0:
        raise ValueError("Training data contains no failure records.")

    scale_pos_weight = negative_count / positive_count

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=8,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            max_depth=12,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    }

    return models


def evaluate_model(name, model, X_test, y_test):

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    }

    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)
    print(classification_report(y_test, predictions, zero_division=0))

    return metrics, predictions


def main():

    print("Loading dataset...")
    df = load_data()

    print("Preparing features...")
    X, y = prepare_features(df)

    print("\nTarget distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    models = create_models(y_train)

    results = []
    trained_models = {}

    for name, algorithm in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", create_preprocessor()),
            ("model", algorithm)
        ])

        pipeline.fit(X_train, y_train)

        metrics, predictions = evaluate_model(
            name,
            pipeline,
            X_test,
            y_test
        )

        results.append(metrics)
        trained_models[name] = pipeline

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            display_labels=["No Failure", "Failure"]
        )

        plt.title(f"{name} - Confusion Matrix")
        plt.tight_layout()

        safe_name = name.lower().replace(" ", "_")

        plt.savefig(
            RESULT_DIR / f"{safe_name}_confusion_matrix.png"
        )

        plt.close()

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    results_df.to_csv(
        RESULT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    # Select the best model using F1 score
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    joblib.dump(
        best_model,
        MODEL_DIR / "failure_prediction_model.pkl"
    )

    with open(MODEL_DIR / "model_metadata.json", "w") as file:
        json.dump({
            "best_model": best_model_name,
            "selection_metric": "F1 Score",
            "feature_columns": list(X.columns),
            "target_column": "Machine failure"
        }, file, indent=4)

    print("\nBest model:", best_model_name)
    print("Model saved successfully!")
    print("Model path:", MODEL_DIR)


if __name__ == "__main__":
    main()
