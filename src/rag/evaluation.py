
import json
from datetime import datetime, timezone
from pathlib import Path

from src.rag.retriever import retrieve_documents


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = PROJECT_ROOT / "data" / "processed" / "rag_evaluation"

RESULTS_FILE = RESULTS_DIR / "latest_evaluation.json"


EVALUATION_DATASET = [
    {
        "question": "What are the possible causes of high motor temperature?",
        "relevant_sources": [
            "motor_maintenance.md",
            "temperature_maintenance.md",
            "bearing_maintenance.md"
        ]
    },
    {
        "question": "What should be inspected when motor cooling is insufficient?",
        "relevant_sources": [
            "motor_maintenance.md",
            "temperature_maintenance.md"
        ]
    },
    {
        "question": "What are the common causes of bearing failure?",
        "relevant_sources": [
            "bearing_maintenance.md"
        ]
    },
    {
        "question": "What can cause abnormal rotational speed?",
        "relevant_sources": [
            "motor_maintenance.md"
        ]
    },
    {
        "question": "How should abnormal air and process temperatures be monitored?",
        "relevant_sources": [
            "temperature_maintenance.md"
        ]
    }
]


def precision_at_k(retrieved_sources, relevant_sources, k):

    if k < 1:
        raise ValueError("k must be at least 1.")

    top_k = retrieved_sources[:k]

    if not top_k:
        return 0.0

    relevant_count = sum(
        1 for source in top_k
        if source in relevant_sources
    )

    return relevant_count / len(top_k)


def recall_at_k(retrieved_sources, relevant_sources, k):

    if k < 1:
        raise ValueError("k must be at least 1.")

    relevant_set = set(relevant_sources)

    if not relevant_set:
        return 0.0

    retrieved_set = set(retrieved_sources[:k])

    return len(retrieved_set.intersection(relevant_set)) / len(relevant_set)


def reciprocal_rank(retrieved_sources, relevant_sources):

    relevant_set = set(relevant_sources)

    for rank, source in enumerate(retrieved_sources, start=1):

        if source in relevant_set:
            return 1 / rank

    return 0.0


def evaluate_retrieval(top_k=3):

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    individual_results = []

    precision_scores = []
    recall_scores = []
    reciprocal_ranks = []

    print("\nRAG RETRIEVAL EVALUATION")
    print("=" * 60)

    for index, test_case in enumerate(EVALUATION_DATASET, start=1):

        question = test_case["question"]
        relevant_sources = test_case["relevant_sources"]

        print(f"\nTest Case {index}: {question}")

        documents = retrieve_documents(
            question,
            top_k=top_k
        )

        retrieved_sources = [
            document["source"]
            for document in documents
        ]

        precision = precision_at_k(
            retrieved_sources,
            relevant_sources,
            top_k
        )

        recall = recall_at_k(
            retrieved_sources,
            relevant_sources,
            top_k
        )

        rr = reciprocal_rank(
            retrieved_sources,
            relevant_sources
        )

        precision_scores.append(precision)
        recall_scores.append(recall)
        reciprocal_ranks.append(rr)

        result = {
            "test_case": index,
            "question": question,
            "relevant_sources": relevant_sources,
            "retrieved_sources": retrieved_sources,
            "precision_at_k": round(precision, 4),
            "recall_at_k": round(recall, 4),
            "reciprocal_rank": round(rr, 4)
        }

        individual_results.append(result)

        print("Relevant sources:", relevant_sources)
        print("Retrieved sources:", retrieved_sources)
        print(f"Precision@{top_k}: {precision:.4f}")
        print(f"Recall@{top_k}: {recall:.4f}")
        print(f"Reciprocal Rank: {rr:.4f}")

    total_cases = len(individual_results)

    mean_precision = sum(precision_scores) / total_cases
    mean_recall = sum(recall_scores) / total_cases
    mean_reciprocal_rank = sum(reciprocal_ranks) / total_cases

    summary = {
        "precision_at_k": round(mean_precision, 4),
        "recall_at_k": round(mean_recall, 4),
        "mean_reciprocal_rank": round(mean_reciprocal_rank, 4)
    }

    evaluation_report = {
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "total_test_cases": total_cases,
        "metrics": summary,
        "individual_results": individual_results
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            evaluation_report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 60)
    print("OVERALL RAG RETRIEVAL METRICS")
    print("=" * 60)

    print(f"Mean Precision@{top_k}: {mean_precision:.4f}")
    print(f"Mean Recall@{top_k}: {mean_recall:.4f}")
    print(f"Mean Reciprocal Rank (MRR): {mean_reciprocal_rank:.4f}")

    print("\nEvaluation results saved successfully!")
    print("File:", RESULTS_FILE)

    return evaluation_report


if __name__ == "__main__":

    evaluate_retrieval(top_k=3)
