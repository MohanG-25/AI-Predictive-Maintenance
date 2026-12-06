
import json
from unittest.mock import patch

from src.agents.claim_validator import validate_maintenance_claims


documents = [
    {
        "source": "motor_maintenance.md",
        "content": """
        High motor temperature can be caused by overloading,
        insufficient cooling, blocked ventilation, bearing friction,
        or electrical faults.

        Recommended inspection:
        Check cooling airflow.
        Inspect ventilation openings.
        Review motor load conditions.
        """
    },
    {
        "source": "bearing_maintenance.md",
        "content": """
        Possible bearing problems include insufficient lubrication,
        excessive mechanical load, contamination, and misalignment.

        Recommended inspection:
        Inspect lubrication condition.
        Check shaft alignment.
        Review vibration readings.
        """
    }
]


def mock_gemini_response(result):

    class MockResponse:
        text = json.dumps(result)

    return MockResponse()


def test_supported_claim():

    report = """
    Check cooling airflow and inspect ventilation openings
    as preventative maintenance actions (motor_maintenance.md).
    """

    mock_result = {
        "findings": [],
        "overall_assessment": "pass"
    }

    with patch(
        "src.agents.claim_validator.client.models.generate_content",
        return_value=mock_gemini_response(mock_result)
    ):

        result = validate_maintenance_claims(report, documents)

    print("\nSUPPORTED CLAIM TEST")
    print(result)

    assert result["validation_status"] == "pass"
    assert result["findings"] == []

    print("PASS: Supported claim accepted.")


def test_unsupported_claim():

    report = """
    The machine has confirmed bearing damage and must be replaced
    immediately (bearing_maintenance.md).
    """

    mock_result = {
        "findings": [
            {
                "claim": "The machine has confirmed bearing damage.",
                "issue": "The document does not confirm bearing damage.",
                "source": "bearing_maintenance.md",
                "severity": "high"
            }
        ],
        "overall_assessment": "needs_review"
    }

    with patch(
        "src.agents.claim_validator.client.models.generate_content",
        return_value=mock_gemini_response(mock_result)
    ):

        result = validate_maintenance_claims(report, documents)

    print("\nUNSUPPORTED CLAIM TEST")
    print(result)

    assert result["validation_status"] == "needs_review"
    assert len(result["findings"]) == 1
    assert result["findings"][0]["severity"] == "high"

    print("PASS: Unsupported claim flagged for review.")


if __name__ == "__main__":

    test_supported_claim()
    test_unsupported_claim()

    print("\nAll claim review tests completed.")
