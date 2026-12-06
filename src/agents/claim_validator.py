
import json

from src.rag.embeddings import client

MODEL_NAME = "gemini-3.1-flash-lite"


def validate_maintenance_claims(report, available_documents):

    if not isinstance(report, str) or not report.strip():
        raise ValueError("Report must be a non-empty string.")

    if not isinstance(available_documents, list):
        raise ValueError("Available documents must be a list.")

    if not available_documents:
        return {
            "validation_status": "skipped",
            "reason": "No maintenance documents available.",
            "findings": []
        }

    for document in available_documents:

        if not isinstance(document, dict):
            raise ValueError("Invalid maintenance document.")

        if not isinstance(document.get("source"), str):
            raise ValueError("Document source is missing.")

        if not isinstance(document.get("content"), str):
            raise ValueError("Document content is missing.")

    evidence = [
        {
            "source": document["source"],
            "content": document["content"]
        }
        for document in available_documents
    ]

    prompt = f"""
You are a technical evidence reviewer.

Review the maintenance-related claims and recommendations
in the investigation report using ONLY the supplied documents.

REPORT:
{report}

AVAILABLE MAINTENANCE DOCUMENTS:
{json.dumps(evidence, indent=2)}

Identify:
1. Maintenance claims not supported by the documents.
2. Recommendations not supported by the documents.
3. Possible failure causes incorrectly presented as confirmed defects.
4. Inspection suggestions incorrectly presented as completed inspections.

Return valid JSON only, using this structure:

{{
    "findings": [
        {{
            "claim": "Claim from the report",
            "issue": "Why the claim is unsupported or misleading",
            "source": "Relevant source filename, or null",
            "severity": "high, medium, or low"
        }}
    ],
    "overall_assessment": "pass or needs_review"
}}

If every reviewed claim is supported, return an empty findings list
and overall_assessment as pass.

Do not invent findings.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    if not response.text or not response.text.strip():
        raise ValueError("Claim reviewer returned an empty response.")

    try:
        result = json.loads(response.text.strip())

    except json.JSONDecodeError as error:
        raise ValueError(
            "Claim reviewer returned invalid JSON."
        ) from error

    if not isinstance(result, dict):
        raise ValueError("Invalid claim validation response.")

    if result.get("overall_assessment") not in {
        "pass",
        "needs_review"
    }:
        raise ValueError("Invalid claim validation assessment.")

    if not isinstance(result.get("findings"), list):
        raise ValueError("Invalid claim validation findings.")

    return {
        "validation_status": result["overall_assessment"],
        "reason": None,
        "findings": result["findings"]
    }
