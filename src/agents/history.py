
from src.agents.memory import memory
from src.rag.embeddings import client

MODEL_NAME = "gemini-3.1-flash-lite"


def answer_from_history(user_request, machine_id):

    investigations = memory.get_machine_investigations(
        machine_id=machine_id,
        limit=5
    )

    if not investigations:
        return f"No previous investigations found for machine {machine_id}."

    history_context = []

    for investigation in investigations:

        history_context.append({
            "investigation_id": investigation["id"],
            "request": investigation["user_request"],
            "report": investigation["report"],
            "date": investigation["created_at"]
        })

    prompt = f"""
You are an industrial predictive maintenance AI assistant.

Answer the engineer's question using ONLY the previous
investigation records supplied below.

ENGINEER QUESTION:
{user_request}

MACHINE ID:
{machine_id}

PREVIOUS INVESTIGATIONS:
{history_context}

RULES:
- Use only information from stored investigation records.
- Do not invent historical readings or predictions.
- Clearly identify when a result came from a previous investigation.
- If the records do not contain the requested information, say so.
- Do not present historical readings as current readings.
- Do not claim that a previous prediction guarantees current machine health.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty history response.")

    return response.text.strip()


if __name__ == "__main__":

    machine_id = "1"

    question = (
        "What did we discover during the previous "
        "investigation of machine UDI 1?"
    )

    print("\nMACHINE INVESTIGATION HISTORY")
    print("=" * 50)

    answer = answer_from_history(
        user_request=question,
        machine_id=machine_id
    )

    print(answer)

