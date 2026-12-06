
from src.agents.tools import (
    get_machine_sensor_data,
    predict_machine_health,
    search_maintenance_manuals
)


AVAILABLE_TOOLS = {
    "get_machine_sensor_data": get_machine_sensor_data,
    "predict_machine_health": predict_machine_health,
    "search_maintenance_manuals": search_maintenance_manuals
}

REQUIRED_SENSOR_FIELDS = {
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
}


def validate_execution_plan(plan, sensor_data=None):
    """Validate the plan independently before executing any tools."""

    if not isinstance(plan, dict):
        raise ValueError("Execution plan must be a dictionary.")

    tasks = plan.get("tasks")

    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Execution plan must contain tasks.")

    seen_tools = set()

    for index, task in enumerate(tasks, start=1):

        if not isinstance(task, dict):
            raise ValueError("Every task must be a dictionary.")

        tool_name = task.get("tool")

        if tool_name not in AVAILABLE_TOOLS:
            raise ValueError(f"Unauthorized tool: {tool_name}")

        if tool_name in seen_tools:
            raise ValueError(f"Duplicate tool detected: {tool_name}")

        if task.get("step") != index:
            raise ValueError("Task numbering must be sequential.")

        if not isinstance(task.get("description"), str):
            raise ValueError("Task description must be text.")

        if not task["description"].strip():
            raise ValueError("Task description cannot be empty.")

        seen_tools.add(tool_name)

    # Prediction requires sensor retrieval or valid supplied sensor data.
    if "predict_machine_health" in seen_tools:

        if "get_machine_sensor_data" not in seen_tools:

            if not isinstance(sensor_data, dict):
                raise ValueError(
                    "Prediction requires machine sensor data retrieval."
                )

            missing = REQUIRED_SENSOR_FIELDS - set(sensor_data.keys())

            if missing:
                raise ValueError(
                    f"Supplied sensor data is missing fields: {missing}"
                )

        elif (
            tasks.index(next(
                task for task in tasks
                if task["tool"] == "predict_machine_health"
            ))
            <
            tasks.index(next(
                task for task in tasks
                if task["tool"] == "get_machine_sensor_data"
            ))
        ):
            raise ValueError(
                "Sensor retrieval must happen before prediction."
            )

    # A complete investigation must include all three tools.
    if "get_machine_sensor_data" in seen_tools:

        required_order = [
            "get_machine_sensor_data",
            "predict_machine_health",
            "search_maintenance_manuals"
        ]

        if seen_tools != set(required_order):
            raise ValueError(
                "Full investigation requires sensor retrieval, "
                "prediction and maintenance-manual retrieval."
            )

        actual_order = [
            task["tool"] for task in tasks
        ]

        if actual_order != required_order:
            raise ValueError(
                "Full investigation tasks are not in the required order."
            )

    return True


def validate_tool_result(tool_name, result):
    """Check whether a tool returned usable evidence."""

    if result is None:
        raise ValueError(f"{tool_name} returned no result.")

    if isinstance(result, dict):

        if result.get("success") is False:
            raise ValueError(
                result.get("error", f"{tool_name} reported failure.")
            )

        if tool_name == "get_machine_sensor_data":

            sensor_data = result.get("sensor_data")

            if not isinstance(sensor_data, dict):
                raise ValueError(
                    "Sensor retrieval did not return valid sensor data."
                )

            missing = REQUIRED_SENSOR_FIELDS - set(sensor_data.keys())

            if missing:
                raise ValueError(
                    f"Sensor data is missing required fields: {missing}"
                )

        elif not result:
            raise ValueError(f"{tool_name} returned an empty result.")

    elif isinstance(result, list):

        if not result:
            raise ValueError(f"{tool_name} returned an empty list.")

    else:
        raise ValueError(
            f"{tool_name} returned an unsupported result type."
        )

    return True


def execute_plan(plan, machine_id=None, sensor_data=None):

    # Validate the complete plan before executing any tool.
    validate_execution_plan(plan, sensor_data)

    execution_results = []

    current_machine_id = machine_id
    current_sensor_data = sensor_data

    tasks = plan["tasks"]

    print("\nValidating execution plan...")
    print("Plan validation successful.")

    for task_index, task in enumerate(tasks):

        tool_name = task["tool"]
        description = task["description"]

        print(f"\nExecuting task: {description}")

        try:

            # Task 1: Retrieve machine sensor data.
            if tool_name == "get_machine_sensor_data":

                if not current_machine_id:
                    raise ValueError("Machine ID is required.")

                result = get_machine_sensor_data(current_machine_id)

                validate_tool_result(tool_name, result)

                current_sensor_data = result["sensor_data"]

            # Task 2: Predict machine health.
            elif tool_name == "predict_machine_health":

                if not isinstance(current_sensor_data, dict):
                    raise ValueError(
                        "Sensor data is unavailable. Retrieve it first."
                    )

                result = predict_machine_health(current_sensor_data)

                validate_tool_result(tool_name, result)

            # Task 3: Retrieve maintenance guidance.
            elif tool_name == "search_maintenance_manuals":

                result = search_maintenance_manuals(description)

                validate_tool_result(tool_name, result)

            execution_results.append({
                "step": task["step"],
                "tool": tool_name,
                "status": "success",
                "result": result
            })

            print("Task completed successfully.")

        except Exception as error:

            execution_results.append({
                "step": task["step"],
                "tool": tool_name,
                "status": "failed",
                "error": str(error)
            })

            print("Task failed:", error)

            # Mark all remaining tasks as skipped.
            for remaining_task in tasks[task_index + 1:]:

                execution_results.append({
                    "step": remaining_task["step"],
                    "tool": remaining_task["tool"],
                    "status": "skipped",
                    "reason": "A previous required task failed."
                })

            print("Stopping execution because a task failed.")
            break

    return execution_results


if __name__ == "__main__":

    sample_plan = {
        "goal": "Investigate machine UDI 1",
        "tasks": [
            {
                "step": 1,
                "tool": "get_machine_sensor_data",
                "description": "Retrieve sensor readings for UDI 1."
            },
            {
                "step": 2,
                "tool": "predict_machine_health",
                "description": "Predict machine failure risk."
            },
            {
                "step": 3,
                "tool": "search_maintenance_manuals",
                "description": "Find relevant maintenance guidance."
            }
        ]
    }

    print("\nAI AGENT EXECUTOR")
    print("=" * 45)

    results = execute_plan(
        plan=sample_plan,
        machine_id="1"
    )

    print("\nEXECUTION RESULTS")
    print("=" * 45)

    for result in results:
        print(result)
