
import re


def validate_report_citations(report, available_sources):

    if not isinstance(report, str) or not report.strip():
        raise ValueError("Report must be a non-empty string.")

    if not isinstance(available_sources, list):
        raise ValueError("Available sources must be a list.")

    cited_sources = set(
        re.findall(
            r"\b[A-Za-z0-9_-]+\.md\b",
            report
        )
    )

    allowed_sources = set(available_sources)

    invalid_sources = cited_sources - allowed_sources

    if invalid_sources:
        raise ValueError(
            "Report contains unsupported source citations: "
            f"{sorted(invalid_sources)}"
        )

    return {
        "valid": True,
        "cited_sources": sorted(cited_sources),
        "uncited_sources": sorted(
            allowed_sources - cited_sources
        )
    }
