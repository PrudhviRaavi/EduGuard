"""EduGuard – Student Academic Success & Dropout Risk Prediction."""

from __future__ import annotations

import streamlit as st

from src.artifacts import verify_startup_artifacts

st.set_page_config(
    page_title="EduGuard – Student Academic Success & Dropout Risk Prediction",
    page_icon=":material/school:",
    layout="wide",
)

try:
    feature_count, classes = verify_startup_artifacts()
except Exception as exc:
    st.error(
        f"EduGuard could not initialize its ML pipeline: {exc}",
        title="Startup Artifact Verification Failed",
    )
    st.stop()

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Overview Dashboard",
        icon=":material/dashboard:",
        help="Cohort summary, target class distribution, and First Semester academic indicators.",
        default=True,
    ),
    st.Page(
        "app_pages/individual_assessment.py",
        title="Individual Student Assessment",
        icon=":material/person_search:",
        help="Predict an individual student's outcome using First Semester features and view an explainable summary.",
    ),
    st.Page(
        "app_pages/batch_assessment.py",
        title="Batch Student Assessment",
        icon=":material/upload_file:",
        help="Upload a CSV of student records, validate schema, run batch SVM predictions, and download results.",
    ),
    st.Page(
        "app_pages/risk_analysis.py",
        title="Academic Risk Analysis",
        icon=":material/warning:",
        help="Inspect students predicted as Dropout, review academic risk indicators, and explore supportive interventions.",
    ),
    st.Page(
        "app_pages/student_insights.py",
        title="Student Insights",
        icon=":material/insights:",
        help="Explore First Semester academic patterns, financial indicators, and permutation feature importance.",
    ),
    st.Page(
        "app_pages/model_performance.py",
        title="Model Performance",
        icon=":material/analytics:",
        help="Review Phase 5 evaluation metrics, Baseline vs. Tuned SVM comparison, and model specifications.",
    ),
]

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.caption("EduGuard ML System")
    st.caption("Model: Baseline SVM (First Semester)")
    st.caption(f"Features: 30 raw -> {feature_count} transformed")
    st.caption("Classes: " + ", ".join(classes))

st.title(page.title, icon=page.icon)
page.run()
