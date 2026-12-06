
from unittest.mock import patch

from src.agents.reporter import generate_investigation_report


def test_report_includes_claim_warnings():

    fake_evidence = {
        "successful_tool_results": [
            {
                "agent": "rag_agent",
                "result": {
                    "results": [
                        {
                            "source": "bearing_maintenance.md",
                            "content": (
                                "Inspect lubrication, shaft alignment, "
                                "and vibration readings."
                            )
                        }
                    ]
                }
            }
        ],
        "failed_tool_results": [],
        "available_source_files": ["bearing_maintenance.md"],
        "rag_evidence_available": True
    }

    fake_claim_validation = {
        "validation_status": "needs_review",
        "reason": None,
        "findings": [
            {
                "claim": "The bearing is confirmed damaged.",
                "issue": "The document does not confirm bearing damage.",
                "source": "bearing_maintenance.md",
                "severity": "high"
            }
        ]
    }

    with patch(
        "src.agents.reporter.prepare_report_evidence",
        return_value=fake_evidence
    ), patch(
        "src.agents.reporter.client.models.generate_content"
    ) as mock_generate, patch(
        "src.agents.reporter.validate_maintenance_claims",
        return_value=fake_claim_validation
    ):

        mock_generate.return_value.text = (
            "## 1. Investigation Summary\n"
            "Test report.\n"
            "Source: bearing_maintenance.md"
        )

        from src.agents.reporter import generate_investigation_report

        report = generate_investigation_report(
            "Investigate machine UDI 1.",
            []
        )

    assert "9. Evidence Quality and Validation" in report
    assert "The bearing is confirmed damaged." in report
    assert "The document does not confirm bearing damage." in report
    assert "## 10. Investigation Traceability" in report
    assert "Successful agents" in report
    assert "Maintenance Sources" in report
    assert "Claim Validation Status" in report

    print("PASS: Claim warnings were added to the report.")



def test_report_has_no_warnings_when_claims_pass():

    fake_evidence = {
        "successful_tool_results": [
            {
                "agent": "rag_agent",
                "result": {
                    "results": [
                        {
                            "source": "bearing_maintenance.md",
                            "content": (
                                "Inspect lubrication, shaft alignment, "
                                "and vibration readings."
                            )
                        }
                    ]
                }
            }
        ],
        "failed_tool_results": [],
        "available_source_files": ["bearing_maintenance.md"],
        "rag_evidence_available": True
    }

    fake_claim_validation = {
        "validation_status": "pass",
        "reason": None,
        "findings": []
    }

    with patch(
        "src.agents.reporter.prepare_report_evidence",
        return_value=fake_evidence
    ), patch(
        "src.agents.reporter.client.models.generate_content"
    ) as mock_generate, patch(
        "src.agents.reporter.validate_maintenance_claims",
        return_value=fake_claim_validation
    ):

        mock_generate.return_value.text = (
            "## 1. Investigation Summary\n"
            "Test report.\n"
            "Source: bearing_maintenance.md"
        )

        report = generate_investigation_report(
            "Investigate machine UDI 1.",
            []
        )

    assert "## 10. Investigation Traceability" in report
    assert "Successful agents" in report
    assert "Maintenance Sources" in report
    assert "Claim Validation Status" in report
    assert "Evidence Review Warnings" not in report

    print("PASS: No warning section added when claims pass.")




def test_report_uses_fallback_when_gemini_fails():

    fake_evidence = {
        "successful_tool_results": [
            {
                "agent": "data_agent",
                "result": {
                    "machine_id": 1,
                    "product_id": "M14860",
                    "sensor_data": {
                        "Type": "M",
                        "Air temperature [K]": 298.1
                    }
                }
            },
            {
                "agent": "rag_agent",
                "result": {
                    "results": [
                        {
                            "source": "bearing_maintenance.md",
                            "content": (
                                "Inspect lubrication, shaft alignment, "
                                "and vibration readings."
                            )
                        }
                    ]
                }
            }
        ],
        "failed_tool_results": [],
        "available_source_files": ["bearing_maintenance.md"],
        "rag_evidence_available": True,
        "rag_retrieval_traces": []
    }

    with patch(
        "src.agents.reporter.prepare_report_evidence",
        return_value=fake_evidence
    ), patch(
        "src.agents.reporter.client.models.generate_content",
        side_effect=Exception("503 UNAVAILABLE")
    ), patch(
        "src.agents.reporter.validate_maintenance_claims"
    ) as mock_claim_validation:

        report = generate_investigation_report(
            "Investigate machine UDI 1.",
            []
        )

    # Verify fallback report generation.
    assert "Local evidence-based fallback" in report

    # Verify collected evidence is preserved.
    assert "bearing_maintenance.md" in report
    assert "Inspect lubrication, shaft alignment" in report
    assert "298.1" in report
    # Verify machine identification is included.
    assert "**Machine ID:** 1" in report
    assert "**Product ID:** M14860" in report

    # Verify the claim-validation skip reason is accurate.
    assert "Gemini report generation was unavailable" in report
    assert "because no maintenance documents were available" not in report

    # Verify automated claim validation was not falsely performed.
    assert "Claim validation:** skipped" in report
    mock_claim_validation.assert_not_called()

    # Verify report sections and traceability remain available.
    assert "## 9. Evidence Quality and Validation" in report
    assert "## 10. Investigation Traceability" in report
    assert "Successful agents" in report
    assert "Maintenance Sources" in report

    print("PASS: Local fallback report generated after Gemini failure.")


if __name__ == "__main__":
    test_report_includes_claim_warnings()
    test_report_has_no_warnings_when_claims_pass()
    test_report_uses_fallback_when_gemini_fails()
