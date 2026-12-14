"""Individual Student Assessment page."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.artifacts import (
    load_dataset,
    load_expected_feature_names,
    load_model,
    load_preprocessor,
)
from src.charts import plot_decision_scores
from src.explanations import build_student_assessment_summary
from src.predictor import predict_students
from src.validation import (
    FeatureSchema,
    build_feature_schema,
    validate_academic_consistency,
)

st.caption(
    "Enter First Semester student details (or pre-fill from an actual dataset record) "
    "to run the verified Baseline SVM prediction pipeline."
)

model = load_model()
preprocessor = load_preprocessor()
expected_features = load_expected_feature_names()
dataset = load_dataset()
schema = build_feature_schema(preprocessor, dataset)


def _normalize_value_for_widget(col_name: str, raw_val: Any, feat_schema: FeatureSchema) -> Any:
    if col_name in feat_schema.categorical_options:
        options = feat_schema.categorical_options[col_name]
        clean_val = (
            int(raw_val)
            if isinstance(raw_val, (int, float)) and float(raw_val).is_integer()
            else raw_val
        )
        return clean_val if clean_val in options else options[0]
    bounds = feat_schema.numerical_bounds[col_name]
    return int(round(float(raw_val))) if bounds["is_int"] else float(raw_val)


def sync_form_state_from_row(row: pd.Series, feat_schema: FeatureSchema) -> None:
    """Synchronize all 30 session-state widget keys from a dataset row."""
    for col_name in feat_schema.input_features:
        st.session_state[f"ind_{col_name}"] = _normalize_value_for_widget(
            col_name, row[col_name], feat_schema
        )


def reset_form_state_to_defaults(feat_schema: FeatureSchema, ref_dataset: pd.DataFrame) -> None:
    """Reset all 30 session-state widget keys to cohort mode/median defaults."""
    for col_name in feat_schema.input_features:
        if col_name in feat_schema.categorical_options:
            mode_series = ref_dataset[col_name].dropna().mode()
            default_val = mode_series.iloc[0] if not mode_series.empty else feat_schema.categorical_options[col_name][0]
            st.session_state[f"ind_{col_name}"] = _normalize_value_for_widget(
                col_name, default_val, feat_schema
            )
        else:
            bounds = feat_schema.numerical_bounds[col_name]
            st.session_state[f"ind_{col_name}"] = (
                int(round(bounds["median"])) if bounds["is_int"] else float(bounds["median"])
            )


# Initialize widget keys once on first visit
if "ind_initialized" not in st.session_state:
    sync_form_state_from_row(dataset.iloc[0], schema)
    st.session_state["ind_initialized"] = True
    st.session_state["ind_active_source"] = "Dataset row #0"

with st.container(border=True):
    st.subheader("Pre-fill or reset form inputs")
    row_col, load_col, reset_col = st.columns([2, 1, 1], vertical_alignment="bottom")
    selected_idx = row_col.number_input(
        "Dataset row index (0 to 4423)",
        min_value=0,
        max_value=len(dataset) - 1,
        value=0,
        step=1,
        help="Loads actual First Semester values from artifacts/data.csv into all 30 form inputs.",
    )
    if load_col.button("Load record into form", width="stretch", icon=":material/download:"):
        sync_form_state_from_row(dataset.iloc[int(selected_idx)], schema)
        st.session_state["ind_active_source"] = f"Dataset row #{int(selected_idx)}"
        st.toast(f"Loaded dataset row #{int(selected_idx)} into the form.")
    if reset_col.button("Reset to defaults", width="stretch", icon=":material/restart_alt:"):
        reset_form_state_to_defaults(schema, dataset)
        st.session_state["ind_active_source"] = "Cohort median/mode defaults"
        st.toast("Reset all 30 inputs to cohort defaults.")

    st.caption(f"Current form seed: **{st.session_state.get('ind_active_source', 'Custom')}**")

ACADEMIC_COLS = [
    "Previous qualification",
    "Previous qualification (grade)",
    "Admission grade",
    "Course",
    "Daytime/evening attendance",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
]
FINANCIAL_ENROLL_COLS = [
    "Application mode",
    "Application order",
    "Tuition fees up to date",
    "Debtor",
    "Scholarship holder",
    "Displaced",
    "Educational special needs",
    "International",
]
DEMOGRAPHIC_MACRO_COLS = [
    c for c in schema.input_features if c not in ACADEMIC_COLS and c not in FINANCIAL_ENROLL_COLS
]


def _render_feature_input(col_name: str) -> Any:
    key = f"ind_{col_name}"
    if col_name in schema.categorical_options:
        options = schema.categorical_options[col_name]
        return st.selectbox(
            col_name,
            options=options,
            key=key,
            help="Encoded UCI dataset category value.",
        )

    bounds = schema.numerical_bounds[col_name]
    if bounds["is_int"]:
        return st.number_input(
            col_name,
            min_value=int(bounds["min"]),
            max_value=int(bounds["max"]),
            step=1,
            key=key,
        )
    return st.number_input(
        col_name,
        min_value=float(bounds["min"]),
        max_value=float(bounds["max"]),
        step=0.1,
        format="%.2f",
        key=key,
    )


with st.form("individual_assessment_form"):
    st.subheader("First-semester academic details")
    acad_cols = st.columns(3)
    student_inputs: dict[str, Any] = {}
    for i, col_name in enumerate(ACADEMIC_COLS):
        with acad_cols[i % 3]:
            student_inputs[col_name] = _render_feature_input(col_name)

    st.subheader("Financial & enrollment information")
    fin_cols = st.columns(4)
    for i, col_name in enumerate(FINANCIAL_ENROLL_COLS):
        with fin_cols[i % 4]:
            student_inputs[col_name] = _render_feature_input(col_name)

    st.subheader("Student background & macroeconomic context")
    demo_cols = st.columns(3)
    for i, col_name in enumerate(DEMOGRAPHIC_MACRO_COLS):
        with demo_cols[i % 3]:
            student_inputs[col_name] = _render_feature_input(col_name)

    submitted = st.form_submit_button(
        "Predict student outcome",
        type="primary",
        width="stretch",
        icon=":material/model_training:",
    )

if submitted:
    consistency_warnings = validate_academic_consistency(student_inputs)
    for msg in consistency_warnings:
        st.warning(msg, title="Academic Input Consistency Notice")

    input_df = pd.DataFrame([student_inputs])[schema.input_features]
    result = predict_students(input_df, model, preprocessor, expected_features)
    pred_label = result.predictions[0]
    scores_row = {
        cls: float(result.decision_scores.iloc[0][f"Decision Score ({cls})"])
        for cls in result.classes
    }
    sorted_scores = sorted(scores_row.values(), reverse=True)
    margin_gap = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) >= 2 else 0.0

    st.divider()
    st.subheader("Prediction result")

    res_col, info_col = st.columns([1, 2])
    with res_col:
        if pred_label == "Dropout":
            st.error(f"Predicted outcome: **{pred_label}**", title="Dropout Risk Identified")
        elif pred_label == "Enrolled":
            st.warning(f"Predicted outcome: **{pred_label}**", title="Continued Enrollment")
        else:
            st.success(f"Predicted outcome: **{pred_label}**", title="On Track to Graduate")
        st.metric(
            "Top-2 decision margin gap",
            f"{margin_gap:.3f}",
            help="Raw difference between highest and second-highest OvR decision_function() scores (not a probability).",
        )
        st.caption(
            f"Verified pipeline: 30 First-Semester inputs -> {result.transformed_feature_count} dense features -> SVM `predict()`."
        )

    with info_col:
        st.info(
            "This SVM model (`probability=False`) does not output calibrated probabilities. "
            "The scores below are raw One-vs-Rest `decision_function()` hyperplane margins—they indicate "
            "relative distance from each class boundary, not percentage probabilities.",
            title="Decision Function Limitation",
        )

    st.plotly_chart(
        plot_decision_scores(scores_row),
        width="stretch",
        alt="Bar chart of raw SVM One-vs-Rest decision function scores for Dropout, Enrolled, and Graduate",
    )

    observations, interventions = build_student_assessment_summary(
        student_inputs, pred_label, dataset
    )
    obs_col, int_col = st.columns(2)
    with obs_col:
        with st.container(border=True):
            st.subheader("Explainable assessment summary")
            for item in observations:
                st.markdown(f"- {item}")
    with int_col:
        with st.container(border=True):
            st.subheader("Supportive intervention suggestions")
            for item in interventions:
                st.markdown(f"- {item}")
