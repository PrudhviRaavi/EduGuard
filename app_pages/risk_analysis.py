"""Academic Risk Analysis page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.artifacts import (
    load_dataset,
    load_expected_feature_names,
    load_model,
    load_preprocessor,
)
from src.charts import CLASS_ORDER, plot_metric_by_outcome
from src.explanations import build_student_assessment_summary
from src.predictor import predict_students

PREVIEW_ROW_LIMIT = 200

st.caption(
    "Identify students predicted as Dropout by the Baseline SVM, prioritize outreach using raw "
    "decision margins, and clearly distinguish model predictions from historical outcomes."
)


@st.cache_data(max_entries=2)
def _compute_cohort_predictions(
    _model,
    _preprocessor,
    expected_features: list[str],
    dataset: pd.DataFrame,
) -> pd.DataFrame:
    result = predict_students(dataset, _model, _preprocessor, expected_features)
    enriched = dataset.copy()
    enriched["Predicted Outcome"] = result.predictions
    enriched["Actual Outcome"] = dataset["Target"]
    for col in result.decision_scores.columns:
        enriched[col] = result.decision_scores[col].round(4).values
    return enriched


model = load_model()
preprocessor = load_preprocessor()
expected_features = load_expected_feature_names()
dataset = load_dataset()

cohort_df = _compute_cohort_predictions(model, preprocessor, expected_features, dataset)
predicted_dropout = (
    cohort_df[cohort_df["Predicted Outcome"] == "Dropout"]
    .sort_values("Decision Score (Dropout)", ascending=False)
    .copy()
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total cohort", f"{len(cohort_df):,}")
m2.metric(
    "Predicted Dropout",
    f"{len(predicted_dropout):,}",
    f"{len(predicted_dropout) / len(cohort_df):.1%} of cohort",
)
true_dropout_in_pred = int((predicted_dropout["Actual Outcome"] == "Dropout").sum())
m3.metric(
    "Historical Actual Dropout (among predicted)",
    f"{true_dropout_in_pred:,}",
    f"{true_dropout_in_pred / max(len(predicted_dropout), 1):.1%} on full dataset",
)
m4.metric(
    "Tuition not up to date (pred. Dropout)",
    f"{(predicted_dropout['Tuition fees up to date'] == 0).mean():.1%}",
)

st.info(
    "**Important distinction:** `Actual Outcome` is only available for this historical UCI dataset "
    "(which includes both training and test records). For newly assessed or incoming students, actual "
    "outcomes are not yet known—only the SVM model's `Predicted Outcome` and raw decision margin are available. "
    "Refer to **Model Performance** for held-out test metrics (`n = 885`).",
    title="Model Predictions vs. Historical Actual Outcomes",
)

st.subheader("Predicted vs. Actual Outcome cross-tabulation (full historical dataset)")
crosstab_df = pd.crosstab(
    cohort_df["Actual Outcome"],
    cohort_df["Predicted Outcome"],
    margins=True,
    margins_name="Total",
).reindex(index=[*CLASS_ORDER, "Total"], columns=[*CLASS_ORDER, "Total"], fill_value=0)
st.dataframe(
    crosstab_df,
    width="stretch",
    alt="Cross-tabulation of historical Actual Outcome vs. Baseline SVM Predicted Outcome on the full dataset",
)

st.subheader("Key academic indicators by predicted outcome")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(
        plot_metric_by_outcome(
            cohort_df,
            "Curricular units 1st sem (approved)",
            "1st-Sem Approved Units by Predicted Outcome",
            outcome_col="Predicted Outcome",
        ),
        width="stretch",
        alt="Box plot of 1st-semester approved units grouped by SVM predicted outcome",
    )
with c2:
    st.plotly_chart(
        plot_metric_by_outcome(
            cohort_df,
            "Curricular units 1st sem (grade)",
            "1st-Sem Grade by Predicted Outcome",
            outcome_col="Predicted Outcome",
        ),
        width="stretch",
        alt="Box plot of 1st-semester grades grouped by SVM predicted outcome",
    )

st.subheader("Filter, rank & export predicted Dropout records")
f1, f2 = st.columns(2)
tuition_filter = f1.segmented_control(
    "Tuition fee status",
    options=["All", "Not up to date (0)", "Up to date (1)"],
    default="All",
)
actual_filter = f2.multiselect(
    "Filter by historical Actual Outcome",
    options=CLASS_ORDER,
    default=CLASS_ORDER,
)

filtered = predicted_dropout[predicted_dropout["Actual Outcome"].isin(actual_filter)]
if tuition_filter == "Not up to date (0)":
    filtered = filtered[filtered["Tuition fees up to date"] == 0]
elif tuition_filter == "Up to date (1)":
    filtered = filtered[filtered["Tuition fees up to date"] == 1]

filtered = filtered.sort_values("Decision Score (Dropout)", ascending=False)

st.caption(
    f"Showing **{min(len(filtered), PREVIEW_ROW_LIMIT):,}** of **{len(filtered):,}** "
    f"filtered predicted-Dropout records (ranked by raw `Decision Score (Dropout)` margin, **not** a probability)."
)

display_cols = [
    "Predicted Outcome",
    "Actual Outcome",
    "Decision Score (Dropout)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Tuition fees up to date",
    "Debtor",
    "Scholarship holder",
    "Age at enrollment",
]

st.dataframe(
    filtered[display_cols].head(PREVIEW_ROW_LIMIT),
    width="stretch",
    alt="Ranked table of students predicted as Dropout with First Semester academic and financial indicators",
)

st.download_button(
    "Download complete filtered at-risk cohort CSV",
    data=filtered[display_cols].to_csv(index=True, index_label="Dataset Row Index").encode("utf-8"),
    file_name="eduguard_predicted_dropout_cohort.csv",
    mime="text/csv",
    icon=":material/download:",
)

if not filtered.empty:
    with st.container(border=True):
        st.subheader("Supportive intervention preview for a selected at-risk record")
        idx_choice = st.selectbox(
            "Select record index from filtered at-risk cohort",
            options=filtered.index.tolist(),
        )
        row_dict = filtered.loc[idx_choice].to_dict()
        obs, interventions = build_student_assessment_summary(row_dict, "Dropout", dataset)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Observed 1st-semester indicators**")
            for o in obs:
                st.markdown(f"- {o}")
        with col_b:
            st.markdown("**Recommended supportive interventions**")
            for iv in interventions:
                st.markdown(f"- {iv}")
