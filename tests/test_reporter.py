
from src.agents.reporter import prepare_report_evidence


def test_valid_rag_evidence():

    results = [
        {
            "agent": "rag_agent",
            "status": "success",
            "result": {
                "query": "motor maintenance",
                "results": [
                    {
                        "source": "motor_maintenance.md",
                        "content": "Check cooling airflow and ventilation."
                    }
                ]
            }
        }
    ]

    evidence = prepare_report_evidence(results)

    assert evidence["rag_evidence_available"] is True

    assert evidence["available_source_files"] == [
        "motor_maintenance.md"
    ]

    print("PASS: Valid RAG evidence")


def test_empty_rag_evidence():

    results = [
        {
            "agent": "rag_agent",
            "status": "success",
            "result": {
                "query": "motor maintenance",
                "results": []
            }
        }
    ]

    try:
        prepare_report_evidence(results)

    except ValueError:
        print("PASS: Empty RAG evidence rejected")

    else:
        raise AssertionError(
            "Empty RAG evidence should be rejected."
        )


def test_invalid_sensor_evidence():

    results = [
        {
            "agent": "data_agent",
            "status": "success",
            "result": {
                "sensor_data": {
                    "Type": "M"
                }
            }
        }
    ]

    try:
        prepare_report_evidence(results)

    except ValueError:
        print("PASS: Incomplete sensor evidence rejected")

    else:
        raise AssertionError(
            "Incomplete sensor evidence should be rejected."
        )


def test_unknown_agent():

    results = [
        {
            "agent": "unknown_agent",
            "status": "success",
            "result": {}
        }
    ]

    try:
        prepare_report_evidence(results)

    except ValueError:
        print("PASS: Unknown agent rejected")

    else:
        raise AssertionError(
            "Unknown agent should be rejected."
        )


if __name__ == "__main__":

    test_valid_rag_evidence()
    test_empty_rag_evidence()
    test_invalid_sensor_evidence()
    test_unknown_agent()

    print("\nAll reporter evidence tests completed.")
