from src.rag.embeddings import client
from google.genai import types

from src.agents.memory import memory
from src.agents.agent import agent_tools, available_functions


MODEL_NAME = "gemini-3.1-flash-lite"
MAX_ITERATIONS = 6


REQUIRED_SENSOR_FIELDS = {
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
}


def run_react_agent(user_message):

    conversation = memory.get_history()

    conversation.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)]
        )
    )

    current_sensor_data = None
    execution_history = []

    system_instruction = """
You are a ReAct-based industrial predictive maintenance AI assistant.

Use an iterative observe, act, and evaluate process.

Available tools:
- get_machine_sensor_data
- predict_machine_health
- search_maintenance_manuals

Rules:

1. Retrieve machine sensor data before making predictions.
2. Use only actual sensor readings returned by the retrieval tool.
3. Never invent sensor values or prediction results.
4. Search maintenance manuals when relevant.
5. Observe tool results before deciding the next action.
6. If a tool fails, explain the failure instead of inventing results.
7. Never execute unauthorized operations.
8. Never claim to control or shut down equipment.
9. The AI4I dataset contains synthetic records, not live readings.
10. Model predictions are decision-support estimates, not guarantees.

Do not expose private internal reasoning.
Provide concise explanations of actions and evidence.
"""

    for iteration in range(1, MAX_ITERATIONS + 1):

        print(f"\nREACT ITERATION {iteration}")
        print("-" * 45)

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=conversation,
            config=types.GenerateContentConfig(
                tools=agent_tools,
                system_instruction=system_instruction
            )
        )

        if not response.candidates:
            raise RuntimeError(
                "Gemini returned no response candidates."
            )

        candidate = response.candidates[0]
        conversation.append(candidate.content)

        function_calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call
        ]

        # No more tool calls: agent has completed its task.
        if not function_calls:

            answer = (
                response.text
                or "The agent returned no final response."
            )

            memory.add_turn(user_message, answer)

            return answer

        function_response_parts = []

        for function_call in function_calls:

            function_name = function_call.name
            arguments = dict(function_call.args or {})

            print(f"Action selected: {function_name}")

            try:

                if function_name not in available_functions:
                    raise ValueError(
                        f"Unauthorized tool: {function_name}"
                    )

                # Retrieve actual machine sensor data.
                if function_name == "get_machine_sensor_data":

                    result = available_functions[function_name](
                        **arguments
                    )

                    if (
                        not isinstance(result, dict)
                        or not result.get("success")
                    ):
                        raise ValueError(
                            "Machine sensor retrieval failed."
                        )

                    sensor_data = result.get("sensor_data")

                    if not isinstance(sensor_data, dict):
                        raise ValueError(
                            "Invalid sensor data returned."
                        )

                    missing = (
                        REQUIRED_SENSOR_FIELDS - set(sensor_data)
                    )

                    if missing:
                        raise ValueError(
                            f"Missing sensor fields: {missing}"
                        )

                    current_sensor_data = sensor_data

                # Prediction must use retrieved sensor data.
                elif function_name == "predict_machine_health":

                    if current_sensor_data is None:
                        raise ValueError(
                            "Prediction requires machine sensor "
                            "data retrieval first."
                        )

                    result = available_functions[function_name](
                        current_sensor_data
                    )

                    if not isinstance(result, dict):
                        raise ValueError(
                            "Invalid prediction result."
                        )

                # Search relevant maintenance documents.
                elif function_name == "search_maintenance_manuals":

                    result = available_functions[function_name](
                        **arguments
                    )

                    if not isinstance(result, dict):
                        raise ValueError(
                            "Invalid maintenance search result."
                        )

                execution_history.append({
                    "tool": function_name,
                    "status": "success"
                })

                print("Observation: Tool executed successfully.")

            except Exception as error:

                result = {
                    "success": False,
                    "error": str(error)
                }

                execution_history.append({
                    "tool": function_name,
                    "status": "failed",
                    "error": str(error)
                })

                print("Observation: Tool execution failed.")

            function_response_parts.append(
                types.Part.from_function_response(
                    name=function_name,
                    response={"result": result}
                )
            )

        # Feed actual observations back to Gemini.
        conversation.append(
            types.Content(
                role="user",
                parts=function_response_parts
            )
        )

    final_message = (
        "The ReAct agent reached its maximum iteration limit. "
        "The investigation may be incomplete."
    )

    memory.add_turn(user_message, final_message)

    return final_message


if __name__ == "__main__":

    print("\nREACT INDUSTRIAL AI AGENT")
    print("=" * 55)

    while True:

        question = input("\nEngineer: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("ReAct agent session ended.")
            break

        if question.lower() == "clear":
            memory.clear()
            print("Conversation memory cleared.")
            continue

        if not question:
            continue

        print("\nReAct Agent:")

        try:
            answer = run_react_agent(question)
            print("\nFinal Answer:")
            print(answer)

        except Exception as error:
            print("\nAgent error:", error)

