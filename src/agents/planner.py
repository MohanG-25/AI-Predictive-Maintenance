import re
import json

from src.rag.embeddings import client

MODEL_NAME = "gemini-3.1-flash-lite"

ALLOWED_TOOLS = {
    "get_machine_sensor_data",
    "predict_machine_health",
    "search_maintenance_manuals"
}

DEFAULT_RAG_DESCRIPTION = (
    "Search maintenance manuals for relevant inspection guidance "
    "based on the machine's sensor readings, predicted failure risk, "
    "and detected anomalies."
)


def validate_plan(plan):
    """Validate the structure, tools, dependencies and execution order."""

    if not isinstance(plan, dict):
        raise ValueError("The investigation plan must be a JSON object.")

    goal = plan.get("goal")

    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("The plan must contain a valid goal.")

    tasks = plan.get("tasks")

    if not isinstance(tasks, list) or not tasks:
        raise ValueError("The plan must contain a non-empty tasks list.")

    validated_tasks = []
    existing_tools = set()

    for task in tasks:

        if not isinstance(task, dict):
            raise ValueError("Each task must be a JSON object.")

        tool = task.get("tool")
        description = task.get("description")

        if tool not in ALLOWED_TOOLS:
            raise ValueError(f"Unsupported tool: {tool}")

        if tool in existing_tools:
            raise ValueError(f"Duplicate tool detected: {tool}")

        if not isinstance(description, str) or not description.strip():
            raise ValueError(
                f"Task description is missing or invalid for: {tool}"
            )

        existing_tools.add(tool)

        validated_tasks.append({
            "step": len(validated_tasks) + 1,
            "tool": tool,
            "description": description.strip()
        })

    # Prediction requires sensor data retrieval first.
    if "predict_machine_health" in existing_tools:
        if "get_machine_sensor_data" not in existing_tools:
            raise ValueError(
                "Prediction cannot execute without machine sensor retrieval."
            )

    # Enforce order for full machine investigations.
    if "get_machine_sensor_data" in existing_tools:

        required_tools = [
            "get_machine_sensor_data",
            "predict_machine_health",
            "search_maintenance_manuals"
        ]

        missing_tools = [
            tool for tool in required_tools
            if tool not in existing_tools
        ]

        if missing_tools:
            raise ValueError(
                f"Full investigation is missing required tools: {missing_tools}"
            )

        # Enforce the required execution sequence.
        validated_tasks.sort(
            key=lambda task: required_tools.index(task["tool"])
        )

    # Reassign sequential task numbers.
    for step, task in enumerate(validated_tasks, start=1):
        task["step"] = step

    plan["tasks"] = validated_tasks

    return plan



def build_fallback_plan(user_request):

    machine_patterns = [
        r"\bUDI\s*[:#]?\s*(\d+)\b",
        r"\bMACHINE\s*[:#]?\s*(\d+)\b",
        r"\bM\d{5}\b"
    ]

    machine_id = None

    for pattern in machine_patterns:

        match = re.search(
            pattern,
            user_request,
            re.IGNORECASE
        )

        if match:
            machine_id = match.group(0).upper()
            break

    if machine_id:

        return {
            "goal": (
                f"Complete predictive maintenance investigation "
                f"for machine {machine_id}."
            ),
            "planning_mode": "deterministic_fallback",
            "tasks": [
                {
                    "step": 1,
                    "tool": "get_machine_sensor_data",
                    "description": (
                        "Retrieve the machine's actual sensor readings "
                        "from the processed dataset."
                    )
                },
                {
                    "step": 2,
                    "tool": "predict_machine_health",
                    "description": (
                        "Predict machine failure probability and "
                        "detect sensor anomalies using trained ML models."
                    )
                },
                {
                    "step": 3,
                    "tool": "search_maintenance_manuals",
                    "description": DEFAULT_RAG_DESCRIPTION
                }
            ]
        }

    return {
        "goal": "Search maintenance knowledge for the user's request.",
        "planning_mode": "deterministic_fallback",
        "tasks": [
            {
                "step": 1,
                "tool": "search_maintenance_manuals",
                "description": (
                    "Search maintenance manuals for information "
                    "relevant to the user's request."
                )
            }
        ]
    }



def create_investigation_plan(user_request):

    prompt = f"""
You are an AI agent planning assistant for industrial predictive maintenance.

Break the user's request into actionable tasks.

Available tools:
1. get_machine_sensor_data
2. predict_machine_health
3. search_maintenance_manuals

Rules:
- Retrieve sensor data before making predictions.
- Full investigations must include all three tools.
- Follow the order: data, prediction, RAG.
- Standalone maintenance questions can use RAG only.
- Never invent sensor readings.
- Return valid JSON only.

Required structure:
{{
    "goal": "Description of the user's goal",
    "tasks": [
        {{
            "step": 1,
            "tool": "tool_name",
            "description": "Task description"
        }}
    ]
}}

User request:
{user_request}
"""

    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        if not response.text:
            raise ValueError("Gemini returned an empty plan.")

        plan_text = response.text.strip()

        if plan_text.startswith("```"):
            plan_text = plan_text.split("\n", 1)[1]
            plan_text = plan_text.rsplit("```", 1)[0]

        plan = json.loads(plan_text)

        # Add mandatory RAG retrieval for full investigations.
        if isinstance(plan, dict) and isinstance(plan.get("tasks"), list):

            tools = {
                task.get("tool")
                for task in plan["tasks"]
                if isinstance(task, dict)
            }

            if "get_machine_sensor_data" in tools:
                if "search_maintenance_manuals" not in tools:

                    plan["tasks"].append({
                        "step": len(plan["tasks"]) + 1,
                        "tool": "search_maintenance_manuals",
                        "description": DEFAULT_RAG_DESCRIPTION
                    })

        return validate_plan(plan)

    except Exception as error:

        print(
            "\n[PLANNER] Gemini planning failed:",
            str(error)
        )

        print(
            "[PLANNER] Using deterministic fallback plan."
        )

        fallback_plan = build_fallback_plan(user_request)

        return validate_plan(fallback_plan)



if __name__ == "__main__":

    request = (
        "Investigate machine UDI 1, predict its failure risk "
        "and find relevant maintenance guidance."
    )

    print("\nAI AGENT PLANNER")
    print("=" * 45)

    print("\nUser request:")
    print(request)

    plan = create_investigation_plan(request)

    print("\nValidated investigation plan:")
    print(json.dumps(plan, indent=4))

