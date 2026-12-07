
# System Architecture

```mermaid
flowchart TD
    A[Streamlit Dashboard]

    A --> B[Machine Investigation]
    A --> C[RAG Assistant]
    A --> D[Investigation History]

    B --> E[AI Assistant and Router]
    E --> F[Planning and Workflow]
    F --> G[Task Executor]

    G --> H[Data Agent]
    G --> I[Machine Learning Agent]
    G --> J[RAG Agent]

    H --> K[Sensor Dataset]
    I --> L[Failure Prediction Models]
    I --> M[Anomaly Detection]
    J --> N[Maintenance Knowledge Base]

    C --> O[RAG Pipeline]
    O --> N
    O --> P[ChromaDB Retrieval]

    H --> Q[Investigation Evidence]
    I --> Q
    J --> Q

    Q --> R[Report Generation]
    R --> S[Claim and Citation Validation]
    S --> T[Investigation Report]

    T --> U[SQLite Investigation Memory]
    D --> U
```

## Architecture Overview

- **Presentation Layer:** Streamlit dashboard.
- **Agent Layer:** Request routing, planning, task execution, and specialist agents.
- **Machine Learning Layer:** Failure prediction and anomaly detection.
- **RAG Layer:** Maintenance document retrieval and grounded response generation.
- **Validation Layer:** Report evidence, claim, and citation validation.
- **Storage Layer:** Dataset files, ChromaDB vector store, and SQLite investigation memory.
