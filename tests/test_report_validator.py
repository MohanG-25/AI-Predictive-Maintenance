
from src.agents.report_validator import validate_report_citations


def test_valid_citations():

    report = """
    Bearing inspection is recommended.
    Refer to bearing_maintenance.md.
    """

    sources = ["bearing_maintenance.md"]

    result = validate_report_citations(report, sources)

    assert result["valid"] is True

    assert result["cited_sources"] == [
        "bearing_maintenance.md"
    ]

    print("PASS: Valid citation accepted")


def test_invalid_citations():

    report = """
    Refer to bearing_maintenance.md
    and electrical_maintenance.md.
    """

    sources = ["bearing_maintenance.md"]

    try:
        validate_report_citations(report, sources)

    except ValueError:
        print("PASS: Fabricated citation rejected")

    else:
        raise AssertionError(
            "Unsupported citation should be rejected."
        )


def test_uncited_sources():

    report = "Refer to motor_maintenance.md."

    sources = [
        "motor_maintenance.md",
        "temperature_maintenance.md"
    ]

    result = validate_report_citations(report, sources)

    assert result["uncited_sources"] == [
        "temperature_maintenance.md"
    ]

    print("PASS: Uncited sources identified")


if __name__ == "__main__":

    test_valid_citations()
    test_invalid_citations()
    test_uncited_sources()

    print("\nAll citation validation tests completed.")
