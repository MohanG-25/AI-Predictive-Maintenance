
import os
from pathlib import Path

import streamlit as st
import pandas as pd
from dotenv import load_dotenv

# Load local .env credentials
load_dotenv()

# Load Streamlit Cloud Secrets, when available
try:
    if st.secrets.get("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]

    if st.secrets.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]

except Exception:
    # Local development can use the .env file
    pass

# Import project modules only after credentials are loaded
from src.rag.citation_validator import validate_rag_citations
from src.rag.rag_pipeline import generate_rag_answer
from src.agents.assistant import run_assistant
from src.agents.memory import memory



@st.cache_resource
def initialize_vector_store():

    from src.rag.vector_store import (
        build_vector_store,
        get_collection
    )

    try:
        collection = get_collection()

        if collection.count() > 0:
            print("Existing vector store loaded.")
            return collection

        print("Vector store is empty. Rebuilding...")
        
    except Exception as error:
        print(f"Vector store not available: {error}")
        print("Building a new vector store...")

    return build_vector_store()



@st.cache_data
def load_dashboard_data():

    project_root = Path(__file__).resolve().parent

    dataset_path = (
        project_root
        / "data"
        / "processed"
        / "cleaned_ai4i2020.csv"
    )

    return pd.read_csv(dataset_path)


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Predictive Maintenance AI",
    page_icon="⚙️",
    layout="wide"
)


try:
    with st.spinner("Initializing maintenance knowledge base..."):
        initialize_vector_store()

except Exception as error:
    st.error(f"Knowledge base initialization failed: {error}")
    st.stop()

# --------------------------------
# CUSTOM STYLING
# --------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }

    .block-container {
        padding-top: 2rem;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("⚙️ Maintenance AI")

st.sidebar.caption(
    "AI-Powered Predictive Maintenance & Equipment Intelligence"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Machine Investigation",
        "RAG Assistant",
        "Investigation History"
    ]
)



# --------------------------------
# OVERVIEW
# --------------------------------

if page == "Overview":

    st.title("⚙️ Predictive Maintenance Intelligence")
    st.caption(
        "AI-powered equipment health analysis, failure prediction "
        "and maintenance knowledge retrieval"
    )

    st.divider()

    # Dashboard summary
    total_investigations = memory.get_investigation_count()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Total Investigations",
            value=total_investigations,
            help="Total investigations stored in SQLite."
        )

    with col2:
        st.metric(
            label="Machine Learning Models",
            value="2",
            help="Failure prediction and anomaly detection."
        )

    with col3:
        st.metric(
            label="Knowledge Base",
            value="Active",
            help="RAG-based maintenance document retrieval."
        )

    st.divider()


    st.divider()

    # --------------------------------
    # DATASET ANALYTICS
    # --------------------------------

    st.subheader("📊 Machine Dataset Analytics")

    try:

        df = load_dashboard_data()


        # --------------------------------
        # INTERACTIVE FILTERS
        # --------------------------------

        st.markdown("### 🔎 Explore Machine Records")

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:
            selected_type = st.selectbox(
                "Machine Type",
                ["All"] + sorted(df["Type"].dropna().unique().tolist())
            )

        with filter_col2:
            selected_status = st.selectbox(
                "Failure Status",
                ["All", "No Failure", "Failure"]
            )

        filtered_df = df.copy()

        if selected_type != "All":
            filtered_df = filtered_df[
                filtered_df["Type"] == selected_type
            ]

        if selected_status == "No Failure":
            filtered_df = filtered_df[
                filtered_df["Machine failure"] == 0
            ]

        elif selected_status == "Failure":
            filtered_df = filtered_df[
                filtered_df["Machine failure"] == 1
            ]

        st.caption(
            f"Showing {len(filtered_df):,} of {len(df):,} machine records."
        )

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )



        st.download_button(
            label="📥 Download Filtered Machine Data",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_machine_data.csv",
            mime="text/csv",
            use_container_width=True
        )


        st.markdown("### 📈 Sensor Reading Explorer")

        sensor_columns = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]

        selected_sensor = st.selectbox(
            "Select a sensor parameter",
            sensor_columns
        )

        if not filtered_df.empty:

            st.line_chart(
                filtered_df[selected_sensor].reset_index(drop=True)
            )

            st.metric(
                f"Average {selected_sensor}",
                f"{filtered_df[selected_sensor].mean():.2f}"
            )

        else:

            st.info("No machine records match the selected filters.")


        # Dataset summary
        total_machines = len(df)
        failed_machines = int(df["Machine failure"].sum())
        healthy_machines = total_machines - failed_machines

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Machine Records", f"{total_machines:,}")
        col2.metric("Failure Records", f"{failed_machines:,}")
        col3.metric("No Failure Records", f"{healthy_machines:,}")

        # Failure distribution
        st.markdown("### Machine Failure Distribution")

        failure_distribution = pd.Series(
            {
                "No Failure": healthy_machines,
                "Failure": failed_machines
            }
        )

        st.bar_chart(failure_distribution)

        # Failure rate by machine type
        st.markdown("### Failure Rate by Machine Type")

        type_analysis = (
            df.groupby("Type")["Machine failure"]
            .mean()
            .mul(100)
            .reset_index(name="Failure Rate (%)")
        )

        st.bar_chart(
            type_analysis,
            x="Type",
            y="Failure Rate (%)"
        )

        # Failure mode analysis
        st.markdown("### Failure Mode Analysis")

        failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

        failure_mode_counts = (
            df[failure_columns]
            .sum()
            .sort_values(ascending=False)
        )

        st.bar_chart(failure_mode_counts)

        st.caption(
            "Failure mode counts can overlap when a record has multiple "
            "failure indicators. They should not be added together as "
            "unique machine failures."
        )

        # Sensor relationship
        st.markdown("### Sensor Relationship Analysis")

        sensor_data = df[
            [
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Machine failure"
            ]
        ].copy()

        sensor_data["Failure Status"] = sensor_data[
            "Machine failure"
        ].map({
            0: "No Failure",
            1: "Failure"
        })

        st.scatter_chart(
            sensor_data,
            x="Rotational speed [rpm]",
            y="Torque [Nm]",
            color="Failure Status"
        )

    except Exception as error:

        st.error(f"Unable to load dataset analytics: {error}")


    # Main capabilities
    st.subheader("System Capabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🤖 AI & Machine Learning")
        st.markdown("""
        - Machine failure prediction
        - Isolation Forest anomaly detection
        - Sensor data analysis
        - Machine health assessment
        """)

        st.markdown("### 🧠 Intelligent Agents")
        st.markdown("""
        - Multi-agent investigation workflow
        - Dynamic task planning and execution
        - AI-generated investigation reports
        """)

    with col2:
        st.markdown("### 📚 RAG Knowledge System")
        st.markdown("""
        - Maintenance document retrieval
        - Semantic and keyword search
        - Evidence-based maintenance guidance
        - Source citations
        """)

        st.markdown("### 📊 Investigation Management")
        st.markdown("""
        - Investigation history
        - SQLite conversation memory
        - Report evidence validation
        - Claim and citation validation
        """)

    st.divider()

    # Workflow
    st.subheader("Investigation Workflow")

    workflow_col1, workflow_col2, workflow_col3, workflow_col4 = st.columns(4)

    with workflow_col1:
        st.info("**01 — Data**\n\nRetrieve machine sensor readings.")

    with workflow_col2:
        st.info("**02 — Analysis**\n\nPredict failure risk and detect anomalies.")

    with workflow_col3:
        st.info("**03 — Knowledge**\n\nRetrieve relevant maintenance documents.")

    with workflow_col4:
        st.info("**04 — Report**\n\nGenerate an evidence-based investigation report.")

    st.divider()

    # Dataset disclaimer
    st.subheader("About This Project")

    st.write(
        "An experimental AI-powered predictive maintenance system "
        "combining data science, machine learning, Retrieval-Augmented "
        "Generation (RAG), and multi-agent AI workflows."
    )

    st.warning(
        "**Dataset limitation:** This project uses the synthetic AI4I 2020 "
        "dataset. Predictions are experimental, model-based decision-support "
        "outputs. They do not represent live industrial monitoring or "
        "confirmed physical machine conditions."
    )



# --------------------------------
# MACHINE INVESTIGATION
# --------------------------------

elif page == "Machine Investigation":

    st.title("Machine Investigation")

    st.write(
        "Run an AI-powered investigation to evaluate machine "
        "health, predict failure risk, and generate maintenance recommendations."
    )

    user_request = st.text_area(
        "Enter your investigation request",
        placeholder=(
            "Perform a complete investigation of machine UDI 1. "
            "Retrieve sensor readings, predict failure risk, "
            "detect anomalies, and provide maintenance recommendations."
        ),
        height=120
    )

    if st.button("Run Investigation", type="primary"):

        if not user_request.strip():

            st.warning("Please enter an investigation request.")

        else:

            # Clear previous results before a new investigation
            st.session_state.pop("latest_investigation", None)
            st.session_state.pop("latest_response", None)

            with st.spinner(
                "Running multi-agent investigation..."
            ):

                try:

                    result = run_assistant(user_request)

                    if isinstance(result, dict):

                        st.session_state["latest_investigation"] = result

                    else:

                        st.session_state["latest_response"] = result

                except Exception as error:

                    st.error(f"Investigation failed: {error}")

    # Display only the final report to the user
    if "latest_investigation" in st.session_state:

        result = st.session_state["latest_investigation"]

        st.divider()

        st.subheader("Final Investigation Report")

        st.markdown(result.get("report", "No report was generated."))


        # --------------------------------
        # ML PREDICTION VISUALIZATION
        # --------------------------------

        execution_results = result.get("execution_results", [])

        ml_result = next(
            (
                item.get("result", {})
                for item in execution_results
                if item.get("tool") == "predict_machine_health"
                and isinstance(item.get("result"), dict)
            ),
            {}
        )

        prediction = ml_result.get("prediction", {})
        anomaly = ml_result.get("anomaly_detection", {})

        if prediction or anomaly:

            st.divider()
            st.subheader("📊 Machine Health Analytics")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Failure Status",
                    prediction.get("failure_status", "Unavailable")
                )

            with col2:
                probability = prediction.get(
                    "failure_probability_percentage"
                )

                st.metric(
                    "Failure Probability",
                    f"{probability:.2f}%"
                    if isinstance(probability, (int, float))
                    else "Unavailable"
                )

            with col3:
                st.metric(
                    "Anomaly Status",
                    anomaly.get("anomaly_status", "Unavailable")
                )

            if isinstance(probability, (int, float)):
                st.markdown("#### Failure Probability Indicator")

                st.progress(
                    max(0.0, min(float(probability), 100.0)) / 100.0,
                    text=f"Predicted failure probability: {probability:.2f}%"
                )

            anomaly_score = anomaly.get("anomaly_score")

            if isinstance(anomaly_score, (int, float)):
                st.metric(
                    "Anomaly Score",
                    f"{anomaly_score:.4f}"
                )

            st.caption(
                "These are experimental model outputs based on the "
                "available dataset and are not confirmation of physical "
                "machine condition."
            )


    elif "latest_response" in st.session_state:

        st.markdown(st.session_state["latest_response"])




# --------------------------------
# RAG ASSISTANT
# --------------------------------

elif page == "RAG Assistant":

    st.title("📚 Maintenance Knowledge Assistant")

    st.caption(
        "Ask equipment maintenance questions and receive "
        "answers grounded in retrieved maintenance documents."
    )

    st.divider()

    question = st.text_area(
        "Ask your maintenance question",
        placeholder="What are the possible causes of high motor temperature?",
        height=120,
        key="rag_question"
    )

    if st.button(
        "🔎 Generate Answer",
        type="primary",
        use_container_width=True
    ):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            st.session_state.pop("rag_response", None)

            with st.spinner(
                "Retrieving maintenance documents and generating an answer..."
            ):

                try:

                    result = generate_rag_answer(
                             question=question,
                             top_k=3
                    )

                    # Validate generated answer citations
                    citation_validation = validate_rag_citations(
                        answer=result["answer"],
                        sources=result.get("sources", [])
                    )

                    result["citation_validation"] = citation_validation

                    st.session_state["rag_response"] = result

                except Exception as error:

                    st.error(f"RAG processing failed: {error}")

    # Display RAG response
    if "rag_response" in st.session_state:

        result = st.session_state["rag_response"]

        st.divider()

        st.subheader("💡 Generated Answer")

        st.markdown(result["answer"])

        # Citation validation status
        validation = result.get("citation_validation", {})

        st.subheader("🔎 Citation Validation")

        if validation.get("valid"):

            st.success("All citation references are valid.")

        else:

            st.warning("Citation validation identified issues.")

            if validation.get("invalid_citations"):
                st.write(
                    "Invalid citations:",
                    validation["invalid_citations"]
                )

            if validation.get("missing_source_entries"):
                st.write(
                    "Citations missing from Sources section:",
                    validation["missing_source_entries"]
                )

        st.divider()

        st.subheader("📖 Retrieved Sources")

        st.caption(
            f"Documents retrieved: {result['retrieved_document_count']}"
        )

        for source in result.get("sources", []):

            st.markdown(
                f"- **{source['citation']}** — `{source['filename']}`"
            )

        # Generation status
        status = result.get("generation_status", "unknown")

        if status == "success":

            st.success("Answer generated successfully.")

        elif status == "fallback_error":

            st.warning(
                "Documents were retrieved, but AI answer generation "
                "was temporarily unavailable."
            )

        else:

            st.info(f"Generation status: {status}")




# --------------------------------
# INVESTIGATION HISTORY
# --------------------------------

elif page == "Investigation History":

    st.title("Investigation History")

    machine_id = st.text_input(
        "Enter Machine UDI or Product ID",
        placeholder="Example: 1 or M14860"
    )

    if st.button("Retrieve History"):

        if not machine_id.strip():

            st.warning("Please enter a machine identifier.")

        else:

            records = memory.get_machine_investigations(
                machine_id.strip(),
                limit=20
            )

            if not records:

                st.info("No previous investigations found.")

            else:

                st.success(
                    f"Found {len(records)} investigation records."
                )

                for record in records:

                    with st.expander(
                        f"Investigation #{record['id']} - "
                        f"{record['created_at']}"
                    ):

                        st.write(record["user_request"])

                        st.markdown(record["report"])


# --------------------------------
# FOOTER
# --------------------------------

st.sidebar.divider()

st.sidebar.caption(
    "Predictive Maintenance AI | Experimental Project"
)
