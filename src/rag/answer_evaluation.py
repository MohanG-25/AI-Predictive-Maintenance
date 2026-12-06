import time
import json
import re

from src.rag.rag_pipeline import generate_rag_answer
from src.rag.retriever import retrieve_documents
from src.rag.embeddings import client


GENERATION_MODEL = "gemini-3.1-flash-lite"


EVALUATION_QUESTIONS = [
    "What are the possible causes of high motor temperature?",
    "What should be inspected when motor cooling is insufficient?",
    "What are the common causes of bearing failure?",
    "What can cause abnormal rotational speed?",
    "How should abnormal air and process temperatures be monitored?"
]


def calculate_citation_coverage(answer, documents):
    """
    Calculate the proportion of factual answer sentences
    that contain at least one valid citation.
    """

    if not answer or not documents:
        return 0.0

    valid_citations = {
        f"[{index}]"
        for index in range(1, len(documents) + 1)
    }

    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())

    factual_sentences = []

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        # Ignore headings and source-list entries
        if sentence.startswith("#") or sentence.startswith("* ["):
            continue

        if sentence.lower().startswith("sources"):
            continue

        factual_sentences.append(sentence)

    if not factual_sentences:
        return 0.0

    cited_count = 0

    for sentence in factual_sentences:

        citations = re.findall(r"\[\d+\]", sentence)

        if any(citation in valid_citations for citation in citations):
            cited_count += 1

    return cited_count / len(factual_sentences)


def evaluate_answer_quality(question, answer, documents):
    """
    Ask Gemini to evaluate faithfulness and answer relevance.
    """

    context = "\n\n".join(
        f"Source [{index}]: {document['source']}\n"
        f"{document['content']}"
        for index, document in enumerate(documents, start=1)
    )

    prompt = f"""
You are an independent evaluator of a Retrieval-Augmented
Generation (RAG) system for industrial maintenance.

Evaluate the generated answer using only the supplied context.

USER QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

GENERATED ANSWER:
{answer}

Evaluate two metrics:

1. Faithfulness:
   Score 1 to 5.
   5 = All factual claims are supported by the context.
   4 = Mostly supported, with minor unsupported details.
   3 = Some unsupported claims.
   2 = Many unsupported claims.
   1 = Mostly fabricated or unsupported.

2. Answer relevance:
   Score 1 to 5.
   5 = Directly and completely answers the question.
   4 = Mostly answers the question.
   3 = Partially answers the question.
   2 = Weakly related.
   1 = Does not answer the question.

Return ONLY valid JSON:

{{
    "faithfulness": {{
        "score": 5,
        "reason": "Explanation"
    }},
    "answer_relevance": {{
        "score": 5,
        "reason": "Explanation"
    }}
}}

Rules:
- Use integer scores from 1 to 5.
- Do not reward claims that are not supported by the context.
- Treat possible causes as possibilities, not confirmed faults.
- Do not invent evidence.
"""

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    response_text = (response.text or "").strip()

    if response_text.startswith("```"):
        response_text = response_text.split("\n", 1)[1]
        response_text = response_text.rsplit("```", 1)[0].strip()

    evaluation = json.loads(response_text)

    for metric in ["faithfulness", "answer_relevance"]:

        score = evaluation[metric]["score"]

        if (
            not isinstance(score, int)
            or isinstance(score, bool)
            or not 1 <= score <= 5
        ):
            raise ValueError(
                f"Invalid {metric} score returned by evaluator."
            )

    return evaluation



def run_answer_evaluation():

    results = []
    failed_cases = []

    faithfulness_scores = []
    relevance_scores = []
    citation_scores = []

    print("\nRAG ANSWER QUALITY EVALUATION")
    print("=" * 65)

    for index, question in enumerate(EVALUATION_QUESTIONS, start=1):
        print("\nWaiting 20 seconds before the next test...")
        time.sleep(20)


        print(f"\nTest Case {index}: {question}")

        try:
            # Step 1: Retrieve documents once
            documents = retrieve_documents(question, top_k=3)

            if not documents:
                raise ValueError("No documents retrieved.")

            # Step 2: Generate answer using the same documents
            rag_result = generate_rag_answer(
                question,
                documents=documents
            )

            answer = rag_result["answer"]

            # Step 3: Evaluate answer quality
            evaluation = evaluate_answer_quality(
                question,
                answer,
                documents
            )

            # Step 4: Calculate citation coverage
            citation_coverage = calculate_citation_coverage(
                answer,
                documents
            )

            faithfulness = evaluation["faithfulness"]["score"]
            relevance = evaluation["answer_relevance"]["score"]

            faithfulness_scores.append(faithfulness)
            relevance_scores.append(relevance)
            citation_scores.append(citation_coverage)

            result = {
                "test_case": index,
                "question": question,
                "answer": answer,
                "faithfulness": evaluation["faithfulness"],
                "answer_relevance": evaluation["answer_relevance"],
                "citation_coverage": round(citation_coverage, 4)
            }

            results.append(result)

            print("\nFaithfulness:", faithfulness, "/ 5")
            print("Reason:", evaluation["faithfulness"]["reason"])

            print("\nAnswer relevance:", relevance, "/ 5")
            print("Reason:", evaluation["answer_relevance"]["reason"])

            print(
                "\nCitation coverage:",
                f"{citation_coverage:.2%}"
            )

            print("\nTest case completed successfully.")

        except Exception as error:

            print("\nTest case failed:")
            print(str(error))

            failed_cases.append({
                "test_case": index,
                "question": question,
                "error": str(error)
            })

            continue

    print("\nWaiting 20 seconds before the next test...")
    time.sleep(20)

    # Step 5: Calculate metrics using successful test cases only
    total_successful = len(results)

    if total_successful > 0:

        summary = {
            "average_faithfulness": round(
                sum(faithfulness_scores) / total_successful, 2
            ),
            "average_answer_relevance": round(
                sum(relevance_scores) / total_successful, 2
            ),
            "average_citation_coverage": round(
                sum(citation_scores) / total_successful, 4
            )
        }

    else:

        summary = {
            "average_faithfulness": None,
            "average_answer_relevance": None,
            "average_citation_coverage": None
        }

    report = {
        "total_test_cases": len(EVALUATION_QUESTIONS),
        "successful_test_cases": total_successful,
        "failed_test_cases": len(failed_cases),
        "metrics": summary,
        "individual_results": results,
        "failed_cases": failed_cases
    }

    print("\n" + "=" * 65)
    print("OVERALL ANSWER QUALITY")
    print("=" * 65)

    print("Successful test cases:", total_successful)
    print("Failed test cases:", len(failed_cases))

    if total_successful > 0:

        print(
            "Average Faithfulness:",
            summary["average_faithfulness"],
            "/ 5"
        )

        print(
            "Average Answer Relevance:",
            summary["average_answer_relevance"],
            "/ 5"
        )

        print(
            "Average Citation Coverage:",
            f"{summary['average_citation_coverage']:.2%}"
        )

    else:
        print("No successful test cases. Metrics cannot be calculated.")

    return report



if __name__ == "__main__":

    evaluation_report = run_answer_evaluation()

    from pathlib import Path
    from datetime import datetime, timezone

    project_root = Path(__file__).resolve().parents[2]

    output_dir = (
        project_root
        / "data"
        / "processed"
        / "rag_evaluation"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    evaluation_report["evaluation_timestamp"] = (
        datetime.now(timezone.utc).isoformat()
    )

    output_file = output_dir / "answer_quality_evaluation.json"

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            evaluation_report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nAnswer evaluation saved:")
    print(output_file)

