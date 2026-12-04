"""
Streamlit Interface for AutoML Multi-Paradigm Studio
Alternative dashboard providing full interactive access to all 8 projects
with dataset exploration, pipeline execution, live inference, and bottom-right floating guide.
"""

import streamlit as st
import pandas as pd
import numpy as np
import time

from integration_hub import (
    PROJECTS_META,
    get_dataset,
    get_manual_content
)

st.set_page_config(
    page_title="AutoML Multi-Paradigm Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #1e293b;
        border-radius: 12px;
        padding: 16px;
        border: 1px solid #334155;
    }
    .floating-guide {
        position: fixed;
        bottom: 24px;
        right: 24px;
        z-index: 9999;
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        color: white;
        padding: 12px 20px;
        border-radius: 50px;
        box-shadow: 0 10px 25px -5px rgba(79, 70, 229, 0.5);
        font-weight: bold;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Project Selector
st.sidebar.title("⚡ AutoML Studio")
st.sidebar.caption("8 Paradigms from Guide_Complet_Intégration_AutoML.pdf")

project_names = [f"{p['name']} ({p['folder'].split('_')[1]})" for p in PROJECTS_META.values()]
project_keys = list(PROJECTS_META.keys())

selected_idx = st.sidebar.radio(
    "Select Framework:",
    range(len(project_keys)),
    format_func=lambda i: project_names[i]
)

current_proj_id = project_keys[selected_idx]
project = PROJECTS_META[current_proj_id]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Paradigm:** {project['paradigm']}")
st.sidebar.markdown(f"**Reference latency (not measured):** `{project['latency']}`")
st.sidebar.markdown(f"**Export:** `{project['serialization']}`")

# Header
st.title(f"{project['name']} — {project['creator']}")
st.markdown(f"*{project['paradigm']}*")
st.info(project['description'])

# Main Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏛️ Architecture & Overview",
    "📊 Dataset Studio",
    "🚀 Run Pipeline",
    "✨ Live Inference Playground",
    "📖 Project Manual (Full)"
])

# Tab 1: Overview
with tab1:
    col1, col2, col3 = st.columns(3)
    col1.metric("Reference latency (not measured)", project["latency"])
    col2.metric("Task Type", project["task_type"])
    col3.metric("Export Target", project["serialization"].split("/")[0])

    st.subheader("How to train")
    st.markdown("Start the lab from `automl_projects` with `docker compose up -d --build`, "
                "then open http://localhost:8600.")

# Tab 2: Dataset Studio
with tab2:
    st.subheader(f"Dataset: {project['dataset_name']}")
    if st.button("Generate Fresh Dataset"):
        st.session_state["dataset"] = get_dataset(current_proj_id, 300)
        st.success("Fresh dataset generated!")

    data = get_dataset(current_proj_id, 300)
    df = pd.DataFrame(data["preview"])
    st.dataframe(df, use_container_width=True)

LAB_URL = "http://localhost:8600"

# Tabs 3 and 4: training and predictions only run in the AutoML lab
with tab3:
    st.subheader("Training")
    st.info("Real training now runs in the AutoML lab.")
    st.link_button("Open the AutoML lab", LAB_URL)

with tab4:
    st.subheader("Predictions")
    st.info("Predictions now use models trained in the AutoML lab.")
    st.link_button("Open the AutoML lab", LAB_URL)

# Tab 5: Full Manual
with tab5:
    manual = get_manual_content(current_proj_id)
    st.markdown(manual)

# Bottom-Right Floating Guide Indicator
st.sidebar.markdown("---")
st.sidebar.info(f"💡 Bottom-Right Guide: You are viewing the **{project['name']}** project manual and execution guide.")
