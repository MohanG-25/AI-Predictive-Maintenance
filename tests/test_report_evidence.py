
from src.agents.reporter import prepare_report_evidence


execution_results = [
    {
        "step": 1,
        "agent": "data_agent",
        "status": "success",
        "result": {
            "sensor_data": {
                "Type": "M",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 0
            }
        }
    },
    {
        "step": 2,
        "agent": "ml_agent",
        "status": "success",
        "result": {
            "prediction": {
                "failure": False,
                "probability": 0.0004
            },
            "anomaly_detection": {
                "is_anomaly": False,
                "status": "Normal"
            }
        }
    },
    {
        "step": 3,
        "agent": "rag_agent",
        "status": "success",
        "result": {
            "query": "Machine maintenance guidance",
            "results": [
                {
                    "source": "bearing_maintenance.md",
                    "content": "Inspect bearings regularly."
                }
            ],
            "retrieval_metadata": {
                "original_query": "Machine maintenance guidance",
                "rewritten_query": "Bearing maintenance guidance",
                "query_rewriting_status": "success",
                "semantic_candidate_count": 3,
                "keyword_candidate_count": 3,
                "hybrid_result_count": 3,
                "reranking_status": "success",
                "final_retrieved_document_count": 1,
                "requested_top_k": 3,
                "effective_top_k": 3
            }
        }
    }
]


evidence = prepare_report_evidence(execution_results)

successful_agents = [
    item["agent"]
    for item in evidence["successful_tool_results"]
]

print("\nSuccessful agents:", successful_agents)
print("\nRAG retrieval traces:", evidence["rag_retrieval_traces"])

assert successful_agents == [
    "data_agent",
    "ml_agent",
    "rag_agent"
]

assert len(evidence["rag_retrieval_traces"]) == 1

print("\nPASS: All three agents were preserved in report evidence.")
