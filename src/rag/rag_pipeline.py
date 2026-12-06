import json
from src.rag.retriever import retrieve_documents
from src.rag.embeddings import client


GENERATION_MODEL = "gemini-3.1-flash-lite"


def generate_rag_answer(question, top_k=3, documents=None):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    # Step 1: Retrieve documents only if they were not supplied
    retrieval_metadata = None

    if documents is None:
        documents, retrieval_metadata = retrieve_documents(
            question,
            top_k=top_k,
            return_metadata=True
        )

    if not documents:
        return {
            "question": question,
            "answer": "No relevant maintenance information was found.",
            "sources": [],
            "retrieved_document_count": 0
        }

    # Step 2: Prepare context with citation IDs
    context_parts = []
    source_mapping = {}

    for index, document in enumerate(documents, start=1):

        citation_id = f"[{index}]"
        source = document["source"]

        source_mapping[citation_id] = source

        context_parts.append(
            f"""
CITATION: {citation_id}
SOURCE FILE: {source}
RERANK SCORE: {document.get('rerank_score', 'N/A')}

DOCUMENT CONTENT:
{document['content']}
"""
        )

    context = "\n\n".join(context_parts)

    # Step 3: Citation-aware prompt
    prompt = f"""
You are an industrial equipment maintenance assistant.

Answer the user's question using only the supplied maintenance documents.

STRICT RULES:

1. Support technical claims using the supplied documents.
2. Add inline citations such as [1] or [2] immediately after claims.
3. Use only citation IDs provided in the context.
4. Never invent filenames, sources, technical facts, or procedures.
5. If information is insufficient, clearly acknowledge the limitation.
6. Separate possible causes from recommended inspections.
7. Do not interpret a possible cause as a confirmed fault.
8. Do not invent manufacturer-specific temperature limits.
9. This is a decision-support system, not an autonomous safety controller.


CITATION REQUIREMENTS:

1. Every factual sentence must include at least one source citation.
2. Place citations immediately after the claim they support.
3. Use only citation numbers assigned to the supplied context documents, such as [1], [2], and [3].
4. If multiple documents support a claim, cite all relevant sources.
5. Every bullet point containing factual information must include citations.
6. Do not create citations for information that is absent from the documents.
7. If the documents do not contain enough information, explicitly state that the information is unavailable.
8. Keep citations attached to individual claims rather than placing all citations only at the end of a section.


MAINTENANCE KNOWLEDGE:

{context}

USER QUESTION:

{question}

Provide a structured answer with:

1. Possible causes
2. Recommended inspection steps
3. Important limitations
4. Sources

In the Sources section, list the citation IDs and their corresponding filenames.
"""

    
    # Step 4: Generate answer
    try:
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt
        )

        answer = (response.text or "").strip()

        if not answer:
            answer = "The AI model did not return an answer."
            generation_status = "empty_response"
        else:
            generation_status = "success"

    except Exception as error:
        print(f"RAG answer generation failed: {error}")

        answer = (
            "The maintenance documents were retrieved successfully, "
            "but the AI model is temporarily unavailable. "
            "Please retry later."
        )

        generation_status = "fallback_error"

    

    # Step 5: Return answer and source metadata
    sources = [
        {
            "citation": citation_id,
            "filename": source
        }
        for citation_id, source in source_mapping.items()
    ]

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieved_document_count": len(documents),
        "retrieval_metadata": retrieval_metadata,
        "generation_status": generation_status
    }


if __name__ == "__main__":

    question = "What are the possible causes of high motor temperature?"

    result = generate_rag_answer(question)

    print("\nUSER QUESTION:")
    print(result["question"])

    print("\nGEMINI RAG ANSWER:")
    print(result["answer"])

    print("\nSOURCE DOCUMENTS:")

    for source in result["sources"]:
        print(
            f"{source['citation']} - {source['filename']}"
        )

    print("\nRETRIEVAL TRACEABILITY METADATA:")
    print("=" * 45)

    print(
        json.dumps(
            result.get("retrieval_metadata"),
            indent=4
        )
    )

    print("\nGENERATION STATUS:")
    print(result.get("generation_status"))

