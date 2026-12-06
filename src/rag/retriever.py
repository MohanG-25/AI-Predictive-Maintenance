import json
import re

from src.rag.vector_store import get_collection
from src.rag.embeddings import generate_embedding, client


GENERATION_MODEL = "gemini-3.1-flash-lite"

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what",
    "which", "who", "when", "where", "why", "how", "of",
    "to", "for", "in", "on", "with", "and", "or", "by",
    "can", "could", "would", "should", "possible", "please"
}


def tokenize(text):
    """Convert text into useful lowercase search terms."""

    words = re.findall(r"[a-zA-Z0-9]+", text.lower())

    return [
        word for word in words
        if word not in STOP_WORDS and len(word) > 1
    ]



def rewrite_query(question, return_status=False):
    """Rewrite a question and optionally return rewriting status."""

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    prompt = f"""
Rewrite the following question as a concise search query
for an industrial equipment maintenance knowledge base.

Rules:
1. Preserve the original meaning.
2. Keep important technical terms and equipment details.
3. Include relevant synonyms where useful.
4. Do not answer the question.
5. Return only the rewritten search query.

USER QUESTION:
{question}
"""

    try:
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt
        )

        rewritten_query = (response.text or "").strip()

        if rewritten_query:
            result = rewritten_query
            status = "success"
        else:
            result = question.strip()
            status = "fallback_empty_response"

    except Exception as error:
        print(f"Query rewriting failed: {error}")
        print("Using the original question instead.")

        result = question.strip()
        status = "fallback_error"

    if return_status:
        return result, status

    return result


def reciprocal_rank_fusion(semantic_results, keyword_results, top_k):
    """
    Combine semantic and keyword rankings using Reciprocal Rank Fusion.
    """

    rrf_scores = {}
    document_data = {}

    rank_constant = 60

    # Add semantic search rankings
    for rank, document in enumerate(semantic_results, start=1):

        doc_id = document["id"]

        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (
            1 / (rank_constant + rank)
        )

        document_data[doc_id] = document

    # Add keyword search rankings
    for rank, document in enumerate(keyword_results, start=1):

        doc_id = document["id"]

        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + (
            1 / (rank_constant + rank)
        )

        if doc_id not in document_data:
            document_data[doc_id] = document

    # Sort documents by combined score
    ranked_ids = sorted(
        rrf_scores,
        key=lambda doc_id: rrf_scores[doc_id],
        reverse=True
    )

    final_results = []

    for doc_id in ranked_ids[:top_k]:

        document = document_data[doc_id].copy()
        document["hybrid_score"] = round(rrf_scores[doc_id], 6)

        final_results.append(document)

    return final_results



def rerank_documents(query, documents, top_k=3, return_status=False):
    """
    Rerank hybrid retrieval results using Gemini.

    Optionally return reranking status for traceability.
    """

    if not documents:
        if return_status:
            return [], "skipped_no_documents"

        return []

    candidates = []

    for index, document in enumerate(documents, start=1):
        candidates.append({
            "index": index,
            "source": document["source"],
            "content": document["content"][:2000]
        })

    prompt = f"""
You are a document relevance ranking system
for an industrial equipment maintenance knowledge base.

Evaluate how relevant each document is to the user's question.

USER QUESTION:
{query}

DOCUMENTS:
{json.dumps(candidates, indent=2)}

Scoring criteria:
5 = Directly answers the question with highly relevant information.
4 = Very relevant supporting information.
3 = Partially relevant information.
2 = Weakly relevant information.
1 = Not relevant.

Return ONLY valid JSON in this exact format:

{{
    "ranking": [
        {{
            "index": 1,
            "score": 5,
            "reason": "Short explanation"
        }}
    ]
}}

Rules:
1. Include only the supplied document indexes.
2. Do not invent document indexes.
3. Rank documents from highest relevance to lowest relevance.
4. Include each document index at most once.
5. Use integer scores from 1 to 5.
"""

    try:
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt
        )

        response_text = (response.text or "").strip()

        if response_text.startswith("```"):
            response_text = response_text.split("\n", 1)[1]
            response_text = response_text.rsplit("```", 1)[0].strip()

        ranking_data = json.loads(response_text)
        ranking = ranking_data["ranking"]

        if not isinstance(ranking, list):
            raise ValueError("Invalid Gemini ranking format.")

        document_lookup = {
            index: document
            for index, document in enumerate(documents, start=1)
        }

        reranked_documents = []
        used_indexes = set()

        for item in ranking:

            if not isinstance(item, dict):
                continue

            index = item.get("index")
            score = item.get("score")

            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or index not in document_lookup
                or index in used_indexes
                or not isinstance(score, int)
                or isinstance(score, bool)
                or not 1 <= score <= 5
            ):
                continue

            document = document_lookup[index].copy()

            document["rerank_score"] = score
            document["rerank_reason"] = str(
                item.get("reason", "")
            )

            reranked_documents.append(document)
            used_indexes.add(index)

        for index, document in document_lookup.items():

            if index not in used_indexes:
                fallback_document = document.copy()
                fallback_document["rerank_score"] = 0
                fallback_document["rerank_reason"] = (
                    "Not ranked by Gemini; original hybrid order retained."
                )

                reranked_documents.append(fallback_document)

        result = reranked_documents[:top_k]
        status = "success"

    except Exception as error:
        print(f"Reranking failed: {error}")
        print("Using the original hybrid ranking.")

        result = documents[:top_k]
        status = "fallback_error"

    if return_status:
        return result, status

    return result




def retrieve_documents(query, top_k=3, return_metadata=False):

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    # Step 1: Rewrite the question and capture status
    search_query, query_rewrite_status = rewrite_query(
        query,
        return_status=True
    )

    print("\nOriginal question:", query)
    print("Rewritten search query:", search_query)

    keyword_query = f"{query} {search_query}"
    query_tokens = set(tokenize(keyword_query))

    if not query_tokens:
        raise ValueError("No useful search terms found.")

    # Step 2: Connect to ChromaDB
    collection = get_collection()

    total_chunks = collection.count()

    if total_chunks == 0:
        raise ValueError("Vector database is empty. Build it first.")

    effective_top_k = min(top_k, total_chunks)
    candidate_k = min(max(effective_top_k * 3, 10), total_chunks)

    # Step 3: Semantic search
    query_embedding = generate_embedding(search_query)

    semantic_response = collection.query(
        query_embeddings=[query_embedding],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"]
    )

    semantic_results = []

    for index, content in enumerate(semantic_response["documents"][0]):

        metadata = semantic_response["metadatas"][0][index] or {}

        semantic_results.append({
            "id": semantic_response["ids"][0][index],
            "content": content,
            "source": metadata.get("source", "Unknown"),
            "distance": semantic_response["distances"][0][index],
            "retrieval_method": "semantic"
        })

    # Step 4: Keyword search
    stored_documents = collection.get(
        include=["documents", "metadatas"]
    )

    keyword_candidates = []

    for index, content in enumerate(stored_documents["documents"]):

        metadata = stored_documents["metadatas"][index] or {}

        document_tokens = set(tokenize(content))
        matched_terms = query_tokens.intersection(document_tokens)

        if not matched_terms:
            continue

        keyword_score = len(matched_terms) / len(query_tokens)

        if query.lower() in content.lower():
            keyword_score += 0.25

        keyword_candidates.append({
            "id": stored_documents["ids"][index],
            "content": content,
            "source": metadata.get("source", "Unknown"),
            "distance": None,
            "retrieval_method": "keyword",
            "keyword_score": keyword_score
        })

    keyword_candidates.sort(
        key=lambda item: item["keyword_score"],
        reverse=True
    )

    keyword_results = keyword_candidates[:candidate_k]

    # Step 5: Hybrid retrieval using RRF
    hybrid_results = reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
        effective_top_k
    )

    # Step 6: Gemini reranking and status tracking
    final_results, reranking_status = rerank_documents(
        query,
        hybrid_results,
        effective_top_k,
        return_status=True
    )

    # Step 7: Build retrieval metadata
    retrieval_metadata = {
        "original_query": query,
        "rewritten_query": search_query,
        "query_rewriting_status": query_rewrite_status,
        "semantic_candidate_count": len(semantic_results),
        "keyword_candidate_count": len(keyword_results),
        "hybrid_result_count": len(hybrid_results),
        "reranking_status": reranking_status,
        "final_retrieved_document_count": len(final_results),
        "requested_top_k": top_k,
        "effective_top_k": effective_top_k
    }

    print("\nRAG RETRIEVAL TRACEABILITY")
    print("=" * 45)
    print("Query rewriting:", query_rewrite_status)
    print("Semantic candidates:", len(semantic_results))
    print("Keyword candidates:", len(keyword_results))
    print("Hybrid results:", len(hybrid_results))
    print("Reranking:", reranking_status)
    print("Final retrieved documents:", len(final_results))

    if return_metadata:
        return final_results, retrieval_metadata

    return final_results



if __name__ == "__main__":

    question = "What are the possible causes of high motor temperature?"

    print("\nUSER QUESTION:")
    print(question)

    documents = retrieve_documents(question)

    print("\nHYBRID RETRIEVAL RESULTS:")

    for index, document in enumerate(documents, start=1):

        print(f"\n--- Result {index} ---")
        print("Source:", document["source"])
        print("Distance:", document["distance"])
        print("Hybrid score:", document["hybrid_score"])
        print("Content:")
        print(document["content"])
        print("Rerank score:", document["rerank_score"])
        print("Rerank reason:", document["rerank_reason"])

