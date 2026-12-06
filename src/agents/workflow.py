
import json
import re

from src.agents.planner import create_investigation_plan
from src.agents.executor import execute_plan
from src.agents.reporter import generate_investigation_report
from src.agents.memory import memory


def extract_machine_id(user_request):

    patterns = [
        r"\bUDI\s*[:#]?\s*(\d+)\b",
        r"\bMACHINE\s*[:#]?\s*(\d+)\b",
        r"\bM\d{5}\b"
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            user_request,
            re.IGNORECASE
        )

        if match:
            return (
                match.group(1)
                if pattern != patterns[2]
                else match.group(0).upper()
            )

    return None


def run_workflow(user_request):

    print("\n" + "=" * 55)
    print("AI PREDICTIVE MAINTENANCE WORKFLOW")
    print("=" * 55)

    # Step 1: Generate plan
    print("\n[1] Creating investigation plan...")

    plan = create_investigation_plan(user_request)

    print(json.dumps(plan, indent=4))

    # Step 2: Extract machine ID
    machine_id = extract_machine_id(user_request)

    # Step 3: Execute plan
    print("\n[2] Executing investigation plan...")

    execution_results = execute_plan(
        plan=plan,
        machine_id=machine_id
    )

    # Step 4: Generate report
    print("\n[3] Generating investigation report...")

    report = generate_investigation_report(
        user_request=user_request,
        execution_results=execution_results
    )

    print("\n" + "=" * 55)
    print("FINAL INVESTIGATION REPORT")
    print("=" * 55)

    print(report)

    # Step 5: Save investigation to SQLite
    if machine_id and any(
        item.get("status") == "success"
        and item.get("tool") == "get_machine_sensor_data"
        and item.get("result", {}).get("success")
        for item in execution_results
    ):

        memory.add_investigation(
            machine_id=machine_id,
            user_request=user_request,
            report=report,
            execution_results=execution_results
        )

        print("\nInvestigation saved to SQLite memory.")

    else:
        print("\nInvestigation not saved: machine data was not retrieved.")

    return {
        "plan": plan,
        "execution_results": execution_results,
        "report": report
    }


if __name__ == "__main__":

    while True:

        user_request = input("\nEngineer: ").strip()

        if user_request.lower() in ["exit", "quit"]:
            print("Workflow stopped.")
            break

        if not user_request:
            continue

        try:
            run_workflow(user_request)

        except Exception as error:
            print("\nWorkflow error:", error)
