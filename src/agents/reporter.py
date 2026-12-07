from src.agents.report_validator import validate_report_citations
import json
from src.agents.claim_validator import validate_maintenance_claims
from src.rag.embeddings import client

MODEL_NAME = "gemini-3.1-flash-lite"




def prepare_report_evidence(execution_results):

    if not isinstance(execution_results, list):
        raise ValueError("Execution results must be a list.")

    successful_results = []
    failed_results = []
    available_sources = []
    rag_retrieval_traces = []

    required_sensor_fields = {
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    }

    allowed_agents = {
        "data_agent",
        "ml_agent",
        "rag_agent",
        "get_machine_sensor_data",
        "predict_machine_health",
        "search_maintenance_manuals"
    }

    for item in execution_results:

        if not isinstance(item, dict):
            raise ValueError("Invalid execution result entry.")

        status = item.get("status")

        if status == "failed":
            failed_results.append(item)
            continue

        if status != "success":
            continue

        agent_name = item.get("agent") or item.get("tool")
        result = item.get("result")

        if agent_name not in allowed_agents:
            raise ValueError(
                f"Unknown or unsupported agent: {agent_name}"
            )

        if not isinstance(result, dict):
            raise ValueError(
                f"Invalid result returned by {agent_name}."
            )

        # Validate Data Agent evidence.
        if agent_name in {
            "data_agent",
            "get_machine_sensor_data"
        }:

            sensor_data = result.get("sensor_data")

            if not isinstance(sensor_data, dict):
                raise ValueError(
                    "Data Agent evidence contains invalid sensor data."
                )

            missing_fields = (
                required_sensor_fields - set(sensor_data.keys())
            )

            if missing_fields:
                raise ValueError(
                    f"Data Agent evidence is missing sensor fields: "
                    f"{sorted(missing_fields)}"
                )

        # Validate ML Agent evidence.
        elif agent_name in {
            "ml_agent",
            "predict_machine_health"
        }:

            prediction = result.get("prediction")
            anomaly_detection = result.get("anomaly_detection")

            if not isinstance(prediction, dict):
                raise ValueError(
                    "ML Agent evidence is missing failure prediction."
                )

            if not isinstance(anomaly_detection, dict):
                raise ValueError(
                    "ML Agent evidence is missing anomaly detection."
                )

        # Validate RAG Agent evidence.
        elif agent_name in {
            "rag_agent",
            "search_maintenance_manuals"
        }:

            rag_results = result.get("results")

            if not isinstance(rag_results, list):
                raise ValueError(
                    "RAG Agent evidence contains invalid results."
                )

            valid_documents = []

            for document in rag_results:

                if not isinstance(document, dict):
                    continue

                source = document.get("source")
                content = document.get("content")

                if (
                    isinstance(source, str)
                    and source.strip()
                    and isinstance(content, str)
                    and content.strip()
                ):

                    source = source.strip()

                    valid_documents.append({
                        "source": source,
                        "content": content.strip()
                    })

                    if source not in available_sources:
                        available_sources.append(source)

            if not valid_documents:
                raise ValueError(
                    "RAG Agent returned no valid source documents."
                )

            # Preserve validated retrieval metadata.
            retrieval_metadata = result.get("retrieval_metadata")

            if isinstance(retrieval_metadata, dict):

                metadata_fields = [
                    "original_query",
                    "rewritten_query",
                    "query_rewriting_status",
                    "semantic_candidate_count",
                    "keyword_candidate_count",
                    "hybrid_result_count",
                    "reranking_status",
                    "final_retrieved_document_count",
                    "requested_top_k",
                    "effective_top_k"
                ]

                validated_metadata = {
                    field: retrieval_metadata.get(field)
                    for field in metadata_fields
                }

                rag_retrieval_traces.append(validated_metadata)

            else:
                validated_metadata = None

            # Preserve validated RAG evidence.
            result = {
                "query": result.get("query"),
                "results": valid_documents
            }

            if validated_metadata is not None:
                result["retrieval_metadata"] = validated_metadata

        # Record every successful agent, not just the RAG Agent.
        successful_results.append({
            "agent": agent_name,
            "status": "success",
            "result": result
        })

    # Return only after processing every execution record.
    return {
        "successful_tool_results": successful_results,
        "failed_tool_results": failed_results,
        "available_source_files": available_sources,
        "rag_evidence_available": bool(available_sources),
        "rag_retrieval_traces": rag_retrieval_traces
    }


def build_report_traceability(
    evidence,
    citation_validation,
    claim_validation
):

    successful_agents = [
        item["agent"]
        for item in evidence["successful_tool_results"]
    ]

    failed_agents = [
        item["agent"]
        for item in evidence["failed_tool_results"]
    ]


    traceability = {
        "successful_agents": successful_agents,
        "failed_agents": failed_agents,
        "rag_retrieval_traceability": (
            evidence.get("rag_retrieval_traces", [])
        ),
        "retrieved_maintenance_sources": (
            evidence["available_source_files"]
        ),
        "cited_maintenance_sources": (
            citation_validation["cited_sources"]
        ),
        "uncited_maintenance_sources": (
            citation_validation["uncited_sources"]
        ),
        "claim_validation_status": (
            claim_validation["validation_status"]
        ),
        "claim_validation_findings": (
            claim_validation["findings"]
        )
    }

    return traceability



def build_fallback_investigation_report(user_request, evidence):

    report = """
# Predictive Maintenance Investigation Report

> **Generation mode:** Local evidence-based fallback
>
> Gemini report generation was unavailable. This report was assembled
> from the successful agent execution results. Automated AI claim
> validation was not performed.

## 1. Investigation Summary

The investigation workflow collected the available machine data,
ML analysis results, and retrieved maintenance documents.
The findings below are limited to the supplied execution evidence.

## 2. Machine Identification

"""
    
    agent_results = evidence.get("successful_tool_results", [])

    data_results = []
    ml_results = []
    rag_results = []

    
    for item in agent_results:

        agent = item.get("agent")
        result = item.get("result", {})

        if agent in {"data_agent", "get_machine_sensor_data"}:
            data_results.append(result)

        elif agent in {"ml_agent", "predict_machine_health"}:
            ml_results.append(result)

        elif agent in {"rag_agent", "search_maintenance_manuals"}:
            rag_results.extend(result.get("results", []))


    report += f"**Engineer request:** {user_request}\n\n"

    if data_results:

        for result in data_results:

            report += (
                f"**Machine ID:** {result.get('machine_id', 'Not available')}\n\n"
                f"**Product ID:** {result.get('product_id', 'Not available')}\n\n"
            )
    else:
        report += "Machine identification was not retrieved.\n\n"

    
    
    # Section 3: Recorded sensor readings
    report += "## 3. Sensor Readings\n\n"

    if data_results:

        for result in data_results:

            sensor_data = result.get("sensor_data", {})

            report += (
                "The following recorded sensor values were retrieved "
                "from the dataset:\n\n"
                "| Sensor Parameter | Recorded Value |\n"
                "|---|---:|\n"
            )

            sensor_labels = {
                "Type": "Machine Type",
                "Air temperature [K]": "Air Temperature",
                "Process temperature [K]": "Process Temperature",
                "Rotational speed [rpm]": "Rotational Speed",
                "Torque [Nm]": "Torque",
                "Tool wear [min]": "Tool Wear"
            }

            for field, label in sensor_labels.items():

                value = sensor_data.get(field, "Not available")

                units = {
                    "Air temperature [K]": " K",
                    "Process temperature [K]": " K",
                    "Rotational speed [rpm]": " rpm",
                    "Torque [Nm]": " Nm",
                    "Tool wear [min]": " min"
                }

                suffix = units.get(field, "")

                report += (
                    f"| {label} | {value}{suffix} |\n"
                )

            report += "\n"

    else:
        report += "Machine sensor information was not retrieved.\n\n"


    # Section 4: ML Failure Prediction
    report += "## 4. ML Failure Prediction\n\n"

    if ml_results:

        for result in ml_results:

            prediction = result.get("prediction", {})
            anomaly = result.get("anomaly_detection", {})

            report += "### Machine Failure Prediction\n\n"

            report += (
                f"- **Failure Status:** "
                f"{prediction.get('failure_status', 'Not available')}\n"
            )

            probability = prediction.get(
                "failure_probability_percentage"
            )

            if probability is not None:

                report += (
                    f"- **Failure Probability:** {probability}%\n"
                )

            else:

                raw_probability = prediction.get(
                    "failure_probability"
                )

                if raw_probability is not None:
                    report += (
                        f"- **Failure Probability Score:** "
                        f"{raw_probability}\n"
                    )
                else:
                    report += (
                        "- **Failure Probability:** Not available\n"
                    )

            report += "\n"

            report += "### Anomaly Detection Results\n\n"

            report += (
                f"- **Anomaly Status:** "
                f"{anomaly.get('anomaly_status', 'Not available')}\n"
            )

            report += (
                f"- **Anomaly Detected:** "
                f"{anomaly.get('anomaly_detected', 'Not available')}\n"
            )

            anomaly_score = anomaly.get("anomaly_score")

            if anomaly_score is not None:
                report += (
                    f"- **Anomaly Score:** {anomaly_score}\n"
                )

            report += "\n"

            disclaimer = result.get("disclaimer")

            if disclaimer:
                report += f"> **Disclaimer:** {disclaimer}\n\n"

    else:
        report += "Failure prediction was not performed.\n\n"


    # Section 5: Anomaly Detection
    report += "## 5. Anomaly Detection\n\n"

    if ml_results:
        report += (
            "The anomaly detection results are presented in Section 4. "
            "These are model-based findings and do not establish the "
            "physical condition of the equipment.\n\n"
        )
    else:
        report += "Anomaly detection was not performed.\n\n"


    # Section 4 and 5: ML results
    
    # Section 4: ML Failure Prediction
    report += "## 4. ML Failure Prediction\n\n"

    if ml_results:
        for result in ml_results:
            prediction = result.get("prediction", {})

            report += (
                f"- **Failure Status:** "
                f"{prediction.get('failure_status', 'Not available')}\n"
            )

            probability = prediction.get(
                "failure_probability_percentage"
            )

            if probability is not None:
                report += (
                    f"- **Failure Probability:** {probability}%\n"
                )
            else:
                report += (
                    "- **Failure Probability:** Not available\n"
                )

        report += "\n"
    else:
        report += "Failure prediction was not performed.\n\n"


    # Section 5: Anomaly Detection
    report += "## 5. Anomaly Detection\n\n"

    if ml_results:
        for result in ml_results:
            anomaly = result.get("anomaly_detection", {})

            report += (
                f"- **Anomaly Status:** "
                f"{anomaly.get('anomaly_status', 'Not available')}\n"
            )

            report += (
                f"- **Anomaly Detected:** "
                f"{anomaly.get('anomaly_detected', 'Not available')}\n"
            )

            anomaly_score = anomaly.get("anomaly_score")

            if anomaly_score is not None:
                report += (
                    f"- **Anomaly Score:** {anomaly_score}\n"
                )

            disclaimer = result.get("disclaimer")

            if disclaimer:
                report += f"\n> **Disclaimer:** {disclaimer}\n\n"

        report += (
            "These are model-based findings and do not establish "
            "the physical condition of the equipment.\n\n"
        )
    else:
        report += "Anomaly detection was not performed.\n\n"


    # Section 6 and 7: Retrieved maintenance evidence
    report += "## 6. Relevant Maintenance Guidance\n\n"

    if rag_results:

        for index, document in enumerate(rag_results, start=1):

            source = document.get("source", "Unknown source")
            content = document.get("content", "")

            report += (
                f"### Retrieved document {index}: `{source}`\n\n"
            )

            if content:
                report += f"{content}\n\n"
            else:
                report += (
                    "Document content was not available in the result.\n\n"
                )

    else:
        report += "No maintenance documents were retrieved.\n\n"

    report += "## 7. Recommended Inspection Actions\n\n"

    if rag_results:
        report += (
            "Review the retrieved maintenance guidance above and determine "
            "which proposed inspections are applicable to the equipment. "
            "No inspection is claimed to have been performed. "
            "These documents provide general guidance, not "
            "manufacturer-approved instructions.\n\n"
        )
    else:
        report += (
            "No document-supported maintenance recommendations can be "
            "provided because maintenance documents were not retrieved.\n\n"
        )

    # Section 8: Limitations
    report += (
        "## 8. Conclusion and Limitations\n\n"
        "- This report uses the available execution evidence only.\n"
        "- Sensor values are dataset records, not live readings.\n"
        "- The AI4I 2020 dataset contains synthetic equipment records.\n"
        "- ML predictions are decision-support estimates, not guarantees.\n"
        "- No physical inspection or equipment condition verification "
        "is established by these results.\n"
        "- Automated AI claim validation was skipped because report "
        "generation fell back to the local method.\n"
    )

    return report



def generate_investigation_report(user_request, execution_results):

    evidence = prepare_report_evidence(execution_results)

    prompt = f"""
You are an industrial predictive maintenance investigation assistant.

Prepare a technical investigation report using ONLY the
execution evidence supplied below.

USER REQUEST:
{user_request}

EXECUTION EVIDENCE:
{json.dumps(evidence, indent=2, default=str)}

REPORT STRUCTURE:

1. Investigation Summary
2. Machine Identification
3. Sensor Readings
4. ML Failure Prediction
5. Anomaly Detection
6. Relevant Maintenance Guidance
7. Recommended Inspection Actions
8. Conclusion and Limitations

STRICT EVIDENCE RULES:

1. Never invent sensor readings, machine identifiers,
   product identifiers, predictions, or inspection results.

2. Report failure probability exactly as supplied.
   Do not calculate or modify it.

3. Distinguish predicted failure from confirmed failure.

4. An anomaly detection result is not proof of equipment damage
   or proof that equipment is physically healthy.

5. Do not claim that a machine is safe or operating normally
   based only on model predictions.

6. Retrieved sensor values are dataset records, NOT live readings.
   Describe them as recorded sensor values or dataset readings.

7. The AI4I 2020 dataset contains synthetic equipment records.

8. Model predictions are decision-support estimates,
   not guarantees of actual equipment condition or future reliability.

9. Do not invent operating limits, thresholds, or manufacturer guidance.

10. If Data Agent evidence is unavailable, explicitly state that
    machine sensor information was not retrieved.

11. If ML Agent evidence is unavailable, explicitly state that
    failure prediction and anomaly detection were not performed.


12. Never display raw JSON, Python dictionaries, or serialized execution results in the final report.

13. Present sensor readings using a readable Markdown table with parameter names and values.

14. Present ML failure prediction as readable fields:
    - Failure status
    - Failure probability percentage
    - Anomaly status
    - Anomaly detection result
    - Anomaly score

15. Do not expose internal tool outputs or raw agent execution data to the report reader.

16. Preserve the exact prediction values supplied in the execution evidence. Do not invent or recalculate values.


RAG SOURCE VALIDATION RULES:

1. Only use maintenance documents present in the supplied
   successful RAG results.

2. The only permitted source filenames are:

{json.dumps(evidence["available_source_files"], indent=2)}

3. Never invent filenames or cite documents that were not retrieved.

4. Use the actual document content to support maintenance guidance.

5. If no RAG evidence is available, explicitly state that
   no maintenance documents were retrieved.

6. Do not generate document-based maintenance recommendations
   when RAG evidence is unavailable.



RECOMMENDATION RULES:

1. Clearly distinguish observed evidence from suggested inspections.

2. Recommendations must be supported by the retrieved
   maintenance document content.

3. Describe recommended inspections as proposed actions,
   not inspections that have already been performed.

4. Do not imply that a potential failure cause is actually
   occurring on the investigated machine unless evidence confirms it.

5. Do not recommend automatic shutdown or equipment control.

6. Do not invent historical trends, vibration measurements,
   lubrication conditions, bearing damage, or inspection findings.

7. When a recommendation is general preventative guidance
   rather than a response to an observed abnormality,
   explicitly identify it as general preventative guidance.

8. Cite the exact retrieved document filename for each
   document-supported maintenance claim.

9. If evidence is insufficient, explicitly mention the limitation
   instead of filling the gap with assumptions.

10. Maintenance recommendations are general guidance,
    not manufacturer-approved instructions.

Write a technically clear, concise report.
"""


    fallback_used = False

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        if not response.text or not response.text.strip():
            raise ValueError(
                "Gemini did not generate an investigation report."
            )

        report = response.text.strip()

    except Exception as error:

        print(
            "\n[REPORT AGENT] Gemini report generation failed."
        )

        print(
            "[REPORT AGENT] Using local evidence-based fallback."
        )

        print(
            "[REPORT AGENT] Error:",
            str(error)
        )

        fallback_used = True

        report = build_fallback_investigation_report(
            user_request,
            evidence
        )

    
    # Validate citations against retrieved RAG sources.
    try:

        citation_validation = validate_report_citations(
            report,
            evidence["available_source_files"]
        )

    except ValueError as error:

        print(
            "\n[REPORT AGENT] Citation validation failed."
        )

        print(
            "[REPORT AGENT] Error:",
            str(error)
        )

        print(
            "[REPORT AGENT] Replacing report with "
            "evidence-based local fallback."
        )

        fallback_used = True

        report = build_fallback_investigation_report(
            user_request,
            evidence
        )

        # Validate the fallback report as well.
        citation_validation = validate_report_citations(
            report,
            evidence["available_source_files"]
        )

    print("\n[REPORT AGENT] Citation validation completed.")

    print(
        "[REPORT AGENT] Cited sources:",
        citation_validation["cited_sources"]
    )

    print(
        "[REPORT AGENT] Uncited sources:",
        citation_validation["uncited_sources"]
    )


        # Extract validated RAG documents for claim review.
    available_documents = []

    for item in evidence["successful_tool_results"]:

        if item["agent"] in {
            "rag_agent",
            "search_maintenance_manuals"
        }:

            available_documents.extend(
                item["result"]["results"]
            )

        # Validate maintenance claims against retrieved documents.
    if fallback_used:

        claim_validation = {
            "validation_status": "skipped",
            "findings": []
        }

        print(
            "\n[REPORT AGENT] Claim validation skipped "
            "because Gemini report generation was unavailable."
        )

    else:

        claim_validation = validate_maintenance_claims(
            report,
            available_documents
        )

    print("\n[REPORT AGENT] Claim validation completed.")

    print(
        "[REPORT AGENT] Validation status:",
        claim_validation["validation_status"]
    )

    print(
        "[REPORT AGENT] Findings:",
        json.dumps(
            claim_validation["findings"],
            indent=2
        )
    )

    # Preserve the original report while clearly flagging
    # claims that require human review.
    
    # Section 9: Evidence Quality and Validation.
    report += "\n\n## 9. Evidence Quality and Validation\n"

    report += (
        f"\n- **Citation validation:** "
        f"{'Passed' if not citation_validation['uncited_sources'] else 'Needs review'}"
    )

    report += (
        f"\n- **Claim validation:** "
        f"{claim_validation['validation_status']}"
    )

    report += (
        f"\n- **Retrieved maintenance documents:** "
        f"{len(evidence['available_source_files'])}"
    )

    report += (
        f"\n- **Claim validation findings:** "
        f"{len(claim_validation['findings'])}"
    )

    if claim_validation["validation_status"] == "needs_review":

        report += (
            "\n\nThe automated claim reviewer identified "
            "statements requiring human verification:\n"
        )

        for finding in claim_validation["findings"]:

            report += (
                f"\n- **Claim:** {finding.get('claim')}\n"
                f"  **Issue:** {finding.get('issue')}\n"
                f"  **Severity:** {finding.get('severity')}\n"
            )

    elif claim_validation["validation_status"] == "skipped":

        report += (
            "\n\nAutomated maintenance claim validation was skipped "
            "because Gemini report generation was unavailable.\n"
        )

    elif claim_validation["validation_status"] == "pass":

        report += (
            "\n\nNo unsupported maintenance claims were identified "
            "by the automated claim reviewer."
        )

    
    
    # Build investigation traceability metadata.
    traceability = build_report_traceability(
        evidence,
        citation_validation,
        claim_validation
    )

    print("\n[REPORT AGENT] Investigation traceability:")
    print(json.dumps(traceability, indent=2))
    

    # Append traceability information to the final report.
    report += "\n\n## 10. Investigation Traceability\n"

    report += "\n### Agent Execution\n"

    report += (
        "\n- **Successful agents:** "
        + ", ".join(traceability["successful_agents"])
    )

    report += (
        "\n- **Failed agents:** "
        + (
            ", ".join(traceability["failed_agents"])
            if traceability["failed_agents"]
            else "None"
        )
    )

    report += "\n\n### Maintenance Sources\n"

    report += (
        "\n- **Retrieved:** "
        + ", ".join(traceability["retrieved_maintenance_sources"])
    )

    report += (
        "\n- **Cited:** "
        + (
            ", ".join(traceability["cited_maintenance_sources"])
            if traceability["cited_maintenance_sources"]
            else "None"
        )
    )

    report += (
        "\n- **Uncited:** "
        + (
            ", ".join(traceability["uncited_maintenance_sources"])
            if traceability["uncited_maintenance_sources"]
            else "None"
        )
    )


    # Add RAG retrieval traceability.
    report += "\n\n### RAG Retrieval Traceability\n"

    retrieval_traces = traceability["rag_retrieval_traceability"]

    if retrieval_traces:

        for index, metadata in enumerate(retrieval_traces, start=1):

            report += f"\n**RAG Retrieval {index}**\n"

            report += (
                f"\n- **Original query:** "
                f"{metadata.get('original_query')}"
            )

            report += (
                f"\n- **Rewritten query:** "
                f"{metadata.get('rewritten_query')}"
            )

            report += (
                f"\n- **Query rewriting:** "
                f"{metadata.get('query_rewriting_status')}"
            )

            report += (
                f"\n- **Semantic candidates:** "
                f"{metadata.get('semantic_candidate_count')}"
            )

            report += (
                f"\n- **Keyword candidates:** "
                f"{metadata.get('keyword_candidate_count')}"
            )

            report += (
                f"\n- **Hybrid results:** "
                f"{metadata.get('hybrid_result_count')}"
            )

            report += (
                f"\n- **Reranking:** "
                f"{metadata.get('reranking_status')}"
            )

            report += (
                f"\n- **Final retrieved documents:** "
                f"{metadata.get('final_retrieved_document_count')}"
            )

            report += (
                f"\n- **Requested top_k:** "
                f"{metadata.get('requested_top_k')}"
            )

            report += (
                f"\n- **Effective top_k:** "
                f"{metadata.get('effective_top_k')}"
            )

    else:
        report += "\n\nNo RAG retrieval metadata was available."


    report += (
        "\n\n### Claim Validation Status\n"
        f"\n- **Status:** {traceability['claim_validation_status']}"
        f"\n- **Findings:** {len(traceability['claim_validation_findings'])}"
    )


    return report


if __name__ == "__main__":

    sample_results = [
        {
            "step": 1,
            "tool": "get_machine_sensor_data",
            "status": "success",
            "result": {
                "success": True,
                "machine_id": "1",
                "product_id": "M14860",
                "sensor_data": {
                    "Type": "M",
                    "Air temperature [K]": 298.1,
                    "Process temperature [K]": 308.6,
                    "Rotational speed [rpm]": 1551.0,
                    "Torque [Nm]": 42.8,
                    "Tool wear [min]": 0.0
                }
            }
        },
        {
            "step": 2,
            "tool": "predict_machine_health",
            "status": "success",
            "result": {
                "prediction": {
                    "machine_failure": 0,
                    "failure_status": "No Failure Predicted",
                    "failure_probability_percentage": 0.04
                },
                "anomaly_detection": {
                    "anomaly_detected": False,
                    "anomaly_status": "Normal",
                    "anomaly_score": 0.1065
                }
            }
        }
    ]

    request = "Investigate machine UDI 1."

    report = generate_investigation_report(
        request,
        sample_results
    )

    print("\nINVESTIGATION REPORT")
    print("=" * 60)
    print(report)
