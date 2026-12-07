# AI-Powered Predictive Maintenance & Equipment Intelligence System

An intelligent predictive maintenance application combining Machine Learning, Retrieval-Augmented Generation (RAG), AI Agents, and equipment analytics to support machine health investigation and maintenance decision-making.

## Project Overview

This project analyzes industrial machine sensor data to estimate equipment failure risk, detect anomalous behavior, retrieve relevant maintenance knowledge, and generate evidence-based investigation reports.

It combines traditional data science techniques with modern Generative AI capabilities through a multi-agent architecture.

## Key Features

### 1. Data Science & Analytics
- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Sensor distribution and correlation analysis
- Failure pattern analysis
- Interactive analytics dashboard

### 2. Machine Learning
- Machine failure prediction
- Logistic Regression, Decision Tree, Random Forest, and XGBoost model evaluation
- Isolation Forest anomaly detection
- SHAP-based model explainability
- Failure probability and anomaly scoring

### 3. Retrieval-Augmented Generation (RAG)
- Maintenance document ingestion
- Document chunking and embeddings
- ChromaDB vector storage
- Semantic and keyword-based hybrid retrieval
- Reciprocal Rank Fusion
- Query rewriting and document reranking
- Grounded responses with source citations
- Citation validation and answer evaluation

### 4. AI Agent System
- Multi-agent investigation workflow
- Specialist Data, ML, RAG, and Report Agents
- Dynamic task planning and execution
- Gemini-powered AI integration
- Function calling and ReAct-style agent workflow
- SQLite-based conversation and investigation memory
- Evidence-based report generation
- Claim and citation validation
- Fallback handling when AI services are unavailable

### 5. Interactive Dashboard
Built with Streamlit, providing:
- Overview and equipment analytics
- Machine investigation workspace
- RAG maintenance assistant
- Investigation history

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Streamlit |
| Machine Learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Generative AI | Google Gemini API |
| RAG | Embeddings, ChromaDB |
| Database | SQLite |
| Testing | Python unittest |
| Development | VS Code, Git, GitHub |

## System Architecture

The application follows a multi-layer architecture:

1. **Data Layer:** Industrial sensor dataset and maintenance documents.
2. **Data Science Layer:** Data cleaning, EDA, and preprocessing.
3. **ML Layer:** Failure prediction, anomaly detection, and explainability.
4. **RAG Layer:** Document retrieval, reranking, and grounded answer generation.
5. **Agent Layer:** Planning, execution, specialist agents, and report generation.
6. **Application Layer:** Streamlit dashboard for interactive investigations.

For a detailed architecture diagram and component explanation, see [System Architecture](docs/architecture.md).

## Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset.

- 10,000 machine records
- Sensor measurements and machine operating parameters
- Machine failure labels
- Multiple failure-mode indicators

**Important:** This is a public synthetic dataset. Model outputs are experimental decision-support results and do not establish the actual physical condition of industrial equipment.

## Project Structure

```text
AI-Predictive-Maintenance/
│
├── app.py
├── run_data_pipeline.py
├── requirements.txt
├── .env.example
│
├── data/
│   ├── raw/
│   └── processed/
│
├── knowledge_base/
│   └── maintenance_manuals/
│
├── models/
│
├── notebooks/
│
├── src/
│   ├── agents/
│   ├── data_science/
│   ├── ml/
│   └── rag/
│
├── tests/
│
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/MohanG-25/AI-Predictive-Maintenance.git
cd AI-Predictive-Maintenance
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

Create your local `.env` file using the example:

```powershell
Copy-Item .env.example .env
```

Add your own Google API credentials to `.env`:

```env
GOOGLE_API_KEY=your_google_api_key
GEMINI_API_KEY=your_gemini_api_key
```

Never commit your actual `.env` file or API credentials to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Testing

Run the project tests from the repository root:

```bash
python -m tests.test_claim_review
python -m tests.test_claim_validator
python -m tests.test_reporter
python -m tests.test_report_claim_integration
python -m tests.test_report_evidence
python -m tests.test_report_validator
```

## Limitations

- The system uses a synthetic industrial dataset rather than live factory sensor streams.
- Predictions depend on the trained models and available dataset features.
- Gemini API availability can affect AI planning, reranking, and report generation.
- Fallback mechanisms provide limited functionality when external AI services are unavailable.
- Generated maintenance reports are decision-support outputs and require engineering verification.

## Future Enhancements

- Live IoT sensor integration
- Real-time equipment monitoring
- Cloud deployment
- Advanced maintenance scheduling
- Improved model monitoring and evaluation
- Persistent cloud-based vector storage

## Disclaimer

This project is developed for educational, experimental, and research purposes. It is not a certified industrial safety or maintenance system.
