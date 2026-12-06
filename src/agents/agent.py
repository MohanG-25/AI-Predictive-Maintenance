
from google.genai import types

from src.agents.memory import memory
from src.agents.tools import (
    get_machine_sensor_data,
    predict_machine_health,
    search_maintenance_manuals
)
from src.rag.embeddings import client


MODEL_NAME = "gemini-3.1-flash-lite"


# Define tools available to Gemini
agent_tools = [
    {
        "function_declarations": [
            {
                "name": "get_machine_sensor_data",
                "description": (
                    "Retrieve sensor readings for a machine using "
                    "its UDI or Product ID."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "machine_id": {
                            "type": "STRING",
                            "description": "Machine UDI or Product ID"
                        }
                    },
                    "required": ["machine_id"]
                }
            },
            {
                "name": "predict_machine_health",
                "description": (
                    "Predict machine failure risk and detect sensor "
                    "anomalies using the trained ML models."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "Type": {"type": "STRING"},
                        "Air temperature [K]": {"type": "NUMBER"},
                        "Process temperature [K]": {"type": "NUMBER"},
                        "Rotational speed [rpm]": {"type": "NUMBER"},
                        "Torque [Nm]": {"type": "NUMBER"},
                        "Tool wear [min]": {"type": "NUMBER"}
                    },
                    "required": [
                        "Type",
                        "Air temperature [K]",
                        "Process temperature [K]",
                        "Rotational speed [rpm]",
                        "Torque [Nm]",
                        "Tool wear [min]"
                    ]
                }
            },
            {
                "name": "search_maintenance_manuals",
                "description": (
                    "Search maintenance manuals using RAG to find "
                    "relevant equipment maintenance information."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "query": {
                            "type": "STRING",
                            "description": "Maintenance question"
                        }
                    },
                    "required": ["query"]
                }
            }
        ]
    }
]


# Map function names to Python functions
available_functions = {
    "get_machine_sensor_data": get_machine_sensor_data,
    "predict_machine_health": predict_machine_health,
    "search_maintenance_manuals": search_maintenance_manuals
}


def run_agent(user_message):

    # Load previous conversation
    conversation = memory.get_history()

    # Add current user message
    conversation.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)]
        )
    )

    # Agent execution loop
    for _ in range(5):

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=conversation,
            config=types.GenerateContentConfig(
                tools=agent_tools,
                system_instruction="""
You are an industrial predictive maintenance AI assistant.

Use the available tools whenever machine data, predictions,
anomaly detection, or maintenance manual information is needed.

For machine investigations:
1. Retrieve the machine's sensor data.
2. Use the prediction tool with the retrieved readings.
3. Search relevant maintenance manuals.
4. Explain findings using actual tool results.

Never invent sensor readings or prediction results.
If a machine identifier is not found, explain that clearly.
Clearly distinguish model predictions from confirmed failures.
Do not claim to control or shut down equipment.
The dataset is synthetic and results are for decision support.
"""
            )
        )

        if not response.candidates:
            raise RuntimeError("Gemini returned no response candidates.")

        candidate = response.candidates[0]

        # Add Gemini response to conversation
        conversation.append(candidate.content)

        # Identify requested function calls
        function_calls = [
            part.function_call
            for part in candidate.content.parts
            if part.function_call
        ]

        # If no tool is requested, return final answer
        if not function_calls:

            answer = (
                response.text
                or "The agent returned no text response."
            )

            memory.add_turn(user_message, answer)

            return answer

        # Execute requested tools
        function_response_parts = []

        for function_call in function_calls:

            function_name = function_call.name
            arguments = dict(function_call.args or {})

            if function_name not in available_functions:

                result = {
                    "error": f"Unknown tool: {function_name}"
                }

            else:

                try:
                    result = available_functions[function_name](
                        **arguments
                    )

                except Exception as error:
                    result = {
                        "error": str(error)
                    }

            # Prepare tool response for Gemini
            function_response_parts.append(
                types.Part.from_function_response(
                    name=function_name,
                    response={"result": result}
                )
            )

        # Send tool results back to Gemini
        conversation.append(
            types.Content(
                role="user",
                parts=function_response_parts
            )
        )

    return "The agent reached its maximum tool-call limit."


if __name__ == "__main__":

    print("\nINDUSTRIAL AI AGENT")
    print("=" * 55)

    while True:

        question = input("\nEngineer: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Agent session ended.")
            break

        if question.lower() == "clear":
            memory.clear()
            print("Conversation memory cleared.")
            continue

        if not question:
            continue

        print("\nAI Agent:")

        answer = run_agent(question)

        print(answer)

