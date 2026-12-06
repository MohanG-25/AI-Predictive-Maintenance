import json
import time
from src.rag.embeddings import client
import re

from src.agents.tools import (
    get_machine_sensor_data,
    predict_machine_health,
    search_maintenance_manuals
)

from src.agents.reporter import generate_investigation_report
from src.agents.memory import memory


REQUIRED_SENSOR_FIELDS = {
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
}


SUPERVISOR_MODEL = "gemini-3.1-flash-lite"

ALLOWED_AGENTS = {
    "data_agent",
    "ml_agent",
    "rag_agent",
    "report_agent"
}

# --------------------------------------------------
# SPECIALIST AGENT 1: DATA AGENT
# --------------------------------------------------

def data_agent(machine_id):

    print("\n[DATA AGENT] Retrieving machine sensor records...")

    result = get_machine_sensor_data(machine_id)

    if not isinstance(result, dict) or not result.get("success"):
        raise ValueError(
            "Data Agent could not retrieve machine sensor records."
        )

    sensor_data = result.get("sensor_data")

    if not isinstance(sensor_data, dict):
        raise ValueError("Data Agent returned invalid sensor data.")

    missing = REQUIRED_SENSOR_FIELDS - set(sensor_data.keys())

    if missing:
        raise ValueError(
            f"Data Agent returned incomplete sensor data: {missing}"
        )

    print("[DATA AGENT] Sensor records retrieved successfully.")

    return result


# --------------------------------------------------
# SPECIALIST AGENT 2: ML AGENT
# --------------------------------------------------

def ml_agent(sensor_data):

    print("\n[ML AGENT] Analyzing machine health...")

    if not isinstance(sensor_data, dict):
        raise ValueError("ML Agent requires valid sensor data.")

    missing = REQUIRED_SENSOR_FIELDS - set(sensor_data.keys())

    if missing:
        raise ValueError(
            f"ML Agent is missing sensor features: {missing}"
        )

    result = predict_machine_health(sensor_data)

    if not isinstance(result, dict):
        raise ValueError("ML Agent returned an invalid prediction.")

    if "prediction" not in result:
        raise ValueError("ML Agent did not return failure prediction.")

    if "anomaly_detection" not in result:
        raise ValueError("ML Agent did not return anomaly detection.")

    print("[ML AGENT] Prediction and anomaly analysis completed.")

    return result


# --------------------------------------------------
# SPECIALIST AGENT 3: RAG AGENT
# --------------------------------------------------

def rag_agent(user_request, sensor_data=None, ml_results=None):

    print("\n[RAG AGENT] Searching maintenance knowledge...")

    query_parts = [
        "Find relevant industrial equipment maintenance guidance.",
        "Identify inspection procedures, troubleshooting steps, "
        "and preventive maintenance recommendations.",
        "Use the available maintenance manuals as evidence."
    ]

    if sensor_data:
        machine_type = sensor_data.get("Type", "Unknown")

        query_parts.append(
            f"Machine type: {machine_type}."
        )

    if ml_results:
        prediction = ml_results.get("prediction", {})
        anomaly = ml_results.get("anomaly_detection", {})

        failure_status = prediction.get(
            "failure_status", "Not available"
        )

        anomaly_status = anomaly.get(
            "anomaly_status", "Not available"
        )

        query_parts.append(
            f"Failure prediction status: {failure_status}."
        )

        query_parts.append(
            f"Anomaly detection status: {anomaly_status}."
        )

    query = " ".join(query_parts)

    print(f"[RAG AGENT] Retrieval query: {query}")

    result = search_maintenance_manuals(query)

    if not isinstance(result, dict):
        raise ValueError("RAG Agent returned an invalid result.")

    if not result.get("results"):
        raise ValueError("RAG Agent found no maintenance documents.")

    print("[RAG AGENT] Maintenance documents retrieved successfully.")

    return result

# --------------------------------------------------
# SPECIALIST AGENT 4: REPORT AGENT
# --------------------------------------------------

def report_agent(user_request, execution_results):

    print("\n[REPORT AGENT] Preparing investigation report...")

    report = generate_investigation_report(
        user_request=user_request,
        execution_results=execution_results
    )

    if not isinstance(report, str) or not report.strip():
        raise ValueError("Report Agent returned an empty report.")

    print("[REPORT AGENT] Report generated successfully.")

    return report


# --------------------------------------------------
# SUPERVISOR AGENT
# --------------------------------------------------

def extract_machine_id(user_request):

    patterns = [
        r"\bUDI\s*[:#]?\s*(\d+)\b",
        r"\bMACHINE\s*[:#]?\s*(\d+)\b",
        r"\bM\d{5}\b"
    ]

    for pattern in patterns:

        match = re.search(pattern, user_request, re.IGNORECASE)

        if match:
            return match.group(1) if match.lastindex else match.group(0)

    return None



def create_supervisor_plan(user_request):

    print("\n[SUPERVISOR] Creating dynamic execution plan...")

    prompt = f"""
You are the supervisor of a predictive maintenance
multi-agent system.

Available specialist agents:

1. data_agent:
   Retrieves recorded machine sensor data.

2. ml_agent:
   Predicts machine failure probability and detects anomalies.
   Requires data_agent first.

3. rag_agent:
   Retrieves relevant maintenance guidance.
   Can execute independently or after data_agent and ml_agent.

4. report_agent:
   Generates the final investigation report.
   Must always execute last.

Analyze the engineer's request and select only the
necessary agents.

Rules:
- Select data_agent only when the request requires
  machine-specific sensor readings or machine-specific analysis.
- Select ml_agent for failure prediction, risk assessment,
  machine health, or ML analysis. It requires data_agent first.
- Select rag_agent for maintenance guidance, recommendations,
  inspections, or troubleshooting. It can work without data_agent.
- report_agent is always mandatory and must be last.
- data_agent is not mandatory for general maintenance questions.
- Respect all dependencies.
- Do not invent additional agents.
- Return JSON only.

Required JSON structure:

{{
    "reasoning_summary": "Brief explanation of agent selection",
    "agents": [
        "data_agent",
        "ml_agent",
        "rag_agent",
        "report_agent"
    ]
}}

Engineer request:
{user_request}
"""

    try:
        response = client.models.generate_content(
            model=SUPERVISOR_MODEL,
            contents=prompt
        )

        raw_response = response.text

        if not raw_response or not raw_response.strip():
            raise ValueError("Gemini returned an empty supervisor plan.")

        raw_response = raw_response.strip()

        if raw_response.startswith("```"):
            raw_response = raw_response.replace("```json", "")
            raw_response = raw_response.replace("```", "")
            raw_response = raw_response.strip()

        plan = json.loads(raw_response)

        if not isinstance(plan, dict):
            raise ValueError("Supervisor returned an invalid plan.")

    except Exception as error:

        print("\n[SUPERVISOR] Dynamic planning failed.")
        print("[SUPERVISOR] Using deterministic fallback plan.")
        print(f"[SUPERVISOR] Error: {error}")

        machine_id = extract_machine_id(user_request)

        if machine_id:

            plan = {
                "reasoning_summary": (
                    "Machine-specific investigation requires "
                    "sensor data retrieval, ML analysis, "
                    "maintenance document retrieval and reporting."
                ),
                "agents": [
                    "data_agent",
                    "ml_agent",
                    "rag_agent",
                    "report_agent"
                ]
            }

        else:

            plan = {
                "reasoning_summary": (
                    "General maintenance guidance requires "
                    "maintenance document retrieval and reporting."
                ),
                "agents": [
                    "rag_agent",
                    "report_agent"
                ]
            }

    # Validate the selected agents.

    agents = plan.get("agents")

    if not isinstance(agents, list) or not agents:
        raise ValueError("Supervisor plan contains no agents.")

    if any(agent not in ALLOWED_AGENTS for agent in agents):
        raise ValueError("Supervisor selected an unauthorized agent.")

    if len(agents) != len(set(agents)):
        raise ValueError("Supervisor plan contains duplicate agents.")

    # Report Agent must always be last.
    if agents[-1] != "report_agent":
        raise ValueError("Report Agent must execute last.")

    # Data Agent must execute first whenever selected.
    if "data_agent" in agents and agents[0] != "data_agent":
        raise ValueError("Data Agent must execute first.")

    # ML Agent requires Data Agent.
    if "ml_agent" in agents and "data_agent" not in agents:
        raise ValueError("ML Agent requires Data Agent.")

    # Enforce the preferred execution order.
    agent_order = {
        "data_agent": 1,
        "ml_agent": 2,
        "rag_agent": 3,
        "report_agent": 4
    }

    actual_order = [agent_order[agent] for agent in agents]

    if actual_order != sorted(actual_order):
        raise ValueError("Invalid agent execution order.")

    print("\n[SUPERVISOR] Execution plan:")

    for index, agent in enumerate(agents, start=1):
        print(f"{index}. {agent}")

    return plan


def execute_with_retry(agent_function, *args, max_attempts=3):

    retryable_status_codes = {
        429, 500, 502, 503, 504
    }

    retryable_exception_names = {
        "TimeoutError",
        "ConnectionError",
        "ConnectError",
        "ReadTimeout",
        "WriteTimeout",
        "ConnectTimeout",
        "PoolTimeout",
        "TimeoutException"
    }

    for attempt in range(1, max_attempts + 1):

        try:
            return agent_function(*args)

        except Exception as error:

            status_code = (
                getattr(error, "code", None)
                or getattr(error, "status_code", None)
            )

            exception_name = type(error).__name__

            is_retryable = (
                status_code in retryable_status_codes
                or exception_name in retryable_exception_names
            )

            if not is_retryable:
                raise

            if attempt == max_attempts:

                print(
                    f"[SUPERVISOR] Maximum retry attempts reached: "
                    f"{max_attempts}"
                )

                raise

            wait_time = 5 * attempt

            print(
                f"[SUPERVISOR] Temporary error "
                f"(attempt {attempt}/{max_attempts}): {error}"
            )

            print(
                f"[SUPERVISOR] Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)

    raise RuntimeError("Agent execution failed after retries.")




def run_supervisor(user_request):

    print("\nDYNAMIC SUPERVISOR AGENT")
    print("=" * 55)

    execution_results = []

    try:

        # Step 1: Generate the execution plan.
        plan = create_supervisor_plan(user_request)

        selected_agents = plan["agents"]

        machine_id = extract_machine_id(user_request)

        if "data_agent" in selected_agents and not machine_id:
            raise ValueError(
                "A machine identifier is required for this investigation."
            )

        memory_machine_id = machine_id or "GENERAL"

        if machine_id:
            print(f"Machine identified: {machine_id}")
        else:
            print("General maintenance query: no machine ID required.")

        print("\n[SUPERVISOR] Starting dynamic delegation...")

        sensor_data = None
        ml_result = None
        execution_failed = False

        # Step 2: Execute selected agents.
        
        # Step 2: Execute selected agents.
        for step, agent_name in enumerate(selected_agents, start=1):

            print(f"\n[SUPERVISOR] Delegating to {agent_name}...")

            try:

                if agent_name == "data_agent":

                    result = execute_with_retry(
                        data_agent,
                        machine_id
                    )

                    sensor_data = result["sensor_data"]

                elif agent_name == "ml_agent":

                    if sensor_data is None:
                        raise ValueError(
                            "ML Agent requires Data Agent results."
                        )

                    result = execute_with_retry(
                        ml_agent,
                        sensor_data
                    )

                    ml_result = result

                elif agent_name == "rag_agent":

                    result = execute_with_retry(
                        rag_agent,
                        user_request,
                        sensor_data,
                        ml_result
                    )
                    

                elif agent_name == "report_agent":

                    result = execute_with_retry(
                        report_agent,
                        user_request,
                        execution_results
                    )

                # Record successful agent execution.
                execution_results.append({
                    "step": step,
                    "agent": agent_name,
                    "status": "success",
                    "result": result
                })

                print(
                    f"[SUPERVISOR] {agent_name} "
                    "completed successfully."
                )

            except Exception as agent_error:

                print(
                    f"\n[SUPERVISOR] {agent_name} failed: "
                    f"{agent_error}"
                )

                execution_results.append({
                    "step": step,
                    "agent": agent_name,
                    "status": "failed",
                    "error": str(agent_error)
                })

                execution_failed = True
                break


        # Step 3: Stop safely if any agent failed.
        if execution_failed:

            failure_report = (
                "Investigation failed during agent execution. "
                "The supervisor stopped further execution to avoid "
                "generating a report from incomplete results."
            )

            print("\n" + "=" * 55)
            print("INVESTIGATION FAILED")
            print("=" * 55)
            print(failure_report)

            memory.add_investigation(
                machine_id=memory_machine_id,
                user_request=user_request,
                report=failure_report,
                execution_results=execution_results
            )

            print("\nFailed investigation saved to SQLite memory.")

            return failure_report

        # Step 4: Display the final report.
        if not execution_results:
            raise RuntimeError(
                "No agents were executed successfully."
            )

        if execution_results[-1]["agent"] != "report_agent":
            raise RuntimeError(
                "Report Agent did not execute successfully."
            )

        report_result = execution_results[-1]["result"]

        print("\n" + "=" * 55)
        print("FINAL DYNAMIC SUPERVISOR REPORT")
        print("=" * 55)

        print(report_result)

        # Step 5: Save successful investigation.
        memory.add_investigation(
            machine_id=memory_machine_id,
            user_request=user_request,
            report=report_result,
            execution_results=execution_results
        )

        print("\nInvestigation saved to SQLite memory.")

        return report_result

    except Exception as error:

        print("\nSUPERVISOR EXECUTION FAILED:", error)

        return (
            "The investigation could not be completed. "
            f"Reason: {error}"
        )


# --------------------------------------------------
# TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("\nMULTI-AGENT PREDICTIVE MAINTENANCE SYSTEM")
    print("=" * 55)

    request = (
    "Perform a complete investigation of machine UDI 1. "
    "Retrieve its sensor readings, predict failure risk, "
    "detect anomalies, and provide relevant maintenance "
    "recommendations."
    )

    print("\nEngineer request:")
    print(request)

    run_supervisor(request)

    