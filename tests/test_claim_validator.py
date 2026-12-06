
from src.agents.claim_validator import validate_maintenance_claims


def test_no_documents():

    result = validate_maintenance_claims(
        "No maintenance recommendations were made.",
        []
    )

    assert result["validation_status"] == "skipped"
    assert result["findings"] == []

    print("PASS: No-document case handled")


def test_invalid_report():

    try:
        validate_maintenance_claims("", [])

    except ValueError:
        print("PASS: Empty report rejected")

    else:
        raise AssertionError("Empty report should be rejected.")


def test_invalid_document():

    try:
        validate_maintenance_claims(
            "Inspect the motor.",
            [{"source": "motor_maintenance.md"}]
        )

    except ValueError:
        print("PASS: Incomplete document rejected")

    else:
        raise AssertionError("Incomplete document should be rejected.")


if __name__ == "__main__":

    test_no_documents()
    test_invalid_report()
    test_invalid_document()

    print("\nAll claim validator tests completed.")
