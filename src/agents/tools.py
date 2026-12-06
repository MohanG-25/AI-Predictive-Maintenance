
from pathlib import Path
import pandas as pd

from src.ml.predict import predict_machine
from src.rag.retriever import retrieve_documents


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "cleaned_ai4i2020.csv"


# TOOL 1: Retrieve machine sensor readings
def get_machine_sensor_data(machine_id):
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. Run the data pipeline first."
        )

    df = pd.read_csv(DATA_PATH)

    machine_id = str(machine_id).strip()

    # Search using UDI or Product ID
    matching_rows = df[
        (df["UDI"].astype(str) == machine_id) |
        (df["Product ID"].astype(str).str.upper() == machine_id.upper())
    ]

    if matching_rows.empty:
        return {
            "success": False,
            "message": (
                f"Machine '{machine_id}' was not found. "
                "Use a valid UDI or Product ID from the dataset."
            )
        }

    row = matching_rows.iloc[0]

    sensor_data = {
        "Type": row["Type"],
        "Air temperature [K]": float(row["Air temperature [K]"]),
        "Process temperature [K]": float(row["Process temperature [K]"]),
        "Rotational speed [rpm]": float(row["Rotational speed [rpm]"]),
        "Torque [Nm]": float(row["Torque [Nm]"]),
        "Tool wear [min]": float(row["Tool wear [min]"])
    }

    return {
        "success": True,
        "machine_id": machine_id,
        "product_id": str(row["Product ID"]),
        "sensor_data": sensor_data
    }


# TOOL 2: Predict machine failure and detect anomalies
def predict_machine_health(sensor_data=None, **sensor_features):

    # Support both dictionary input and Gemini's individual arguments
    if sensor_data is None:
        sensor_data = sensor_features

    result = predict_machine(sensor_data)

    return result



# TOOL 3: Search maintenance manuals using RAG
def search_maintenance_manuals(query):

    documents, retrieval_metadata = retrieve_documents(
        query,
        top_k=3,
        return_metadata=True
    )

    return {
        "query": query,
        "results": [
            {
                "source": document["source"],
                "content": document["content"],
                "distance": document["distance"],
                "hybrid_score": document.get("hybrid_score"),
                "rerank_score": document.get("rerank_score"),
                "rerank_reason": document.get("rerank_reason")
            }
            for document in documents
        ],
        "retrieval_metadata": retrieval_metadata
    }


if __name__ == "__main__":

    print("\nTESTING AI AGENT TOOLS")
    print("=" * 45)

    # Test 1: Retrieve a machine
    machine = get_machine_sensor_data("1")

    print("\n1. MACHINE SENSOR DATA")
    print(machine)

    # Test 2: Predict machine health
    if machine["success"]:
        prediction = predict_machine_health(
            machine["sensor_data"]
        )

        print("\n2. MACHINE HEALTH PREDICTION")
        print(prediction)

    # Test 3: Search maintenance manuals
    manual_results = search_maintenance_manuals(
        "What causes high motor temperature?"
    )

    print("\n3. MAINTENANCE MANUAL SEARCH")
    print(manual_results)
