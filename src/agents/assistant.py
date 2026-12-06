
from src.agents.router import route_request
from src.agents.workflow import run_workflow
from src.agents.history import answer_from_history


def run_assistant(user_request):

    print("\nAnalyzing user request...")

    route = route_request(user_request)

    intent = route["intent"]
    machine_id = route["machine_id"]

    print(f"Selected intent: {intent}")
    print(f"Machine ID: {machine_id}")

    if intent == "new_investigation":

        if not machine_id:
            return "Please provide a valid machine identifier, such as UDI 1."

        return run_workflow(user_request)

    elif intent == "history_lookup":

        if not machine_id:
            return "Please specify the machine ID whose history you want to retrieve."

        return answer_from_history(user_request, machine_id)

    elif intent == "historical_comparison":

        if not machine_id:
            return "Please specify the machine ID whose investigations you want to compare."

        comparison_request = (
            "Compare the previous investigations for this machine. "
            "Identify changes in sensor readings, failure predictions, "
            "anomaly results, and maintenance recommendations. "
            "Clearly distinguish historical observations from current status. "
            "Original request: " + user_request
        )

        return answer_from_history(comparison_request, machine_id)

    return "Unable to process this request."


if __name__ == "__main__":

    print("AI PREDICTIVE MAINTENANCE ASSISTANT")
    print("=" * 45)

    while True:

        user_request = input("\nYou: ").strip()

        if user_request.lower() in ["exit", "quit"]:
            print("Assistant: Goodbye!")
            break

        if not user_request:
            continue

        try:
            result = run_assistant(user_request)

            if isinstance(result, str):
                print("\nAssistant:", result)

        except Exception as error:
            print("\nAssistant error:", error)
