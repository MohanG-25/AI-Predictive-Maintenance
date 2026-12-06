
import json
import re

from google.genai import types
from src.rag.embeddings import client


MODEL_NAME = "gemini-3.1-flash-lite"

VALID_INTENTS = {
    "new_investigation",
    "history_lookup",
    "historical_comparison"
}


def extract_machine_id(user_request):
    """Extract a machine identifier explicitly mentioned by the user."""

    patterns = [
        r"\bUDI\s*[:#]?\s*(\d+)\b",
        r"\bMACHINE\s*[:#]?\s*(\d+)\b",
        r"\bM\d{5}\b"
    ]

    for pattern in patterns:
        match = re.search(pattern, user_request, re.IGNORECASE)

        if match:
            return match.group(0).upper().replace("UDI", "").replace("MACHINE", "").strip()

    return None



def route_request(user_request):
    """Classify requests using Gemini with deterministic fallback."""

    prompt = f"""
You are an intent classification component for a predictive maintenance AI system.

Classify the user's request into exactly one intent:

1. new_investigation
   Fresh machine investigation, prediction, failure-risk analysis,
   sensor analysis, or maintenance guidance.

2. history_lookup
   Retrieve or review previous investigations.

3. historical_comparison
   Compare multiple previous investigations or changes over time.

Rules:
- Historical requests must not be classified as new investigations.
- Compare requests use historical_comparison.
- Never invent a machine identifier.
- Return JSON only.

Required format:
{{
    "intent": "new_investigation",
    "machine_id": null,
    "reason": "Short explanation"
}}

User request:
{user_request}
"""

    machine_id = extract_machine_id(user_request)

    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )

        if not response.text:
            raise ValueError("Router returned an empty response.")

        result = json.loads(response.text)

        intent = result.get("intent")

        if intent not in VALID_INTENTS:
            raise ValueError("Router returned an unsupported intent.")

        return {
            "intent": intent,
            "machine_id": machine_id,
            "reason": result.get("reason", ""),
            "routing_mode": "gemini"
        }

    except Exception as error:

        print(
            "\n[ROUTER] Gemini classification failed:",
            str(error)
        )

        print(
            "[ROUTER] Using deterministic fallback routing."
        )

        request_lower = user_request.lower()

        comparison_keywords = [
            "compare",
            "comparison",
            "changes between",
            "difference between",
            "trend across"
        ]

        history_keywords = [
            "previous",
            "past investigation",
            "last investigation",
            "investigation history",
            "historical",
            "history",
            "earlier investigation"
        ]

        if any(
            keyword in request_lower
            for keyword in comparison_keywords
        ):

            intent = "historical_comparison"
            reason = "Comparison keyword detected."

        elif any(
            keyword in request_lower
            for keyword in history_keywords
        ):

            intent = "history_lookup"
            reason = "Historical lookup keyword detected."

        else:

            intent = "new_investigation"
            reason = "Default fallback for a new investigation."

        return {
            "intent": intent,
            "machine_id": machine_id,
            "reason": reason,
            "routing_mode": "deterministic_fallback"
        }


if __name__ == "__main__":
    test_requests = [
        "Investigate UDI 1",
        "Show previous investigation for UDI 1",
        "Compare previous investigations for UDI 1"
    ]

    for request in test_requests:
        print("\nUser:", request)
        print("Router:", route_request(request))

