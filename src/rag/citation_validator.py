
import re


def validate_rag_citations(answer, sources):

    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Answer must be a non-empty string.")

    if not isinstance(sources, list):
        raise ValueError("Sources must be a list.")

    # Build the allowed citation mapping
    allowed_citations = {
        source["citation"]: source["filename"]
        for source in sources
        if isinstance(source, dict)
        and "citation" in source
        and "filename" in source
    }

    # Extract inline citation IDs from the answer
    cited_ids = set(
        re.findall(r"\[\d+\]", answer)
    )

    # Extract citation IDs used in the Sources section
    source_section = re.search(
        r"(?im)^#{1,6}\s*(?:\d+\.\s*)?Sources\s*$([\s\S]*)",
        answer
    )

    listed_ids = set()

    if source_section:
        listed_ids = set(
            re.findall(
                r"\[(\d+)\]",
                source_section.group(1)
            )
        )

        listed_ids = {
            f"[{citation_id}]"
            for citation_id in listed_ids
        }

    invalid_citations = cited_ids - set(allowed_citations)

    missing_source_entries = cited_ids - listed_ids

    return {
        "valid": (
            not invalid_citations
            and not missing_source_entries
        ),
        "cited_citations": sorted(cited_ids),
        "invalid_citations": sorted(invalid_citations),
        "missing_source_entries": sorted(missing_source_entries),
        "available_citations": sorted(allowed_citations)
    }
