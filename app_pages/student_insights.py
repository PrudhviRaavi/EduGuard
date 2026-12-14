"""Student Insights page."""

from __future__ import annotations

import streamlit as st

from src.artifacts import load_dataset, load_feature_importance
from src.charts import (
    aggregate_feature_importance,
    plot_binary_indicator_breakdown,
    plot_feature_importance,
    plot_grouped_feature_importance,
    plot_metric_by_outcome,
)

st.caption(
    "Genuine aggregate insights from the 4,424 student records and permutation feature "
    "importance from the verified First Semester SVM model."
)

df = load_dataset()
imp_df = load_feature_importance()

st.subheader("First-semester predictive feature importance")
st.info(
    "Permutation importance measures the drop in Macro F1 when each transformed feature column "
    "is randomly shuffled on the evaluation set. Higher values indicate stronger reliance by the SVM; "
    "negative or near-zero values indicate negligible impact.",
    title="How to Interpret Permutation Importance",
)

view_col, slider_col = st.columns([1, 2], vertical_alignment="bottom")
imp_view = view_col.segmented_control(
    "Feature importance view",
    options=["Aggregated (30 original features)", "Transformed (245 encoded features)"],
    default="Aggregated (30 original features)",
)
top_n = slider_col.slider(
    "Number of top features to display",
    min_value=5,
    max_value=30,
    value=15,
    step=5,
)

if imp_view == "Aggregated (30 original features)":
    st.plotly_chart(
        plot_grouped_feature_importance(imp_df, top_n=top_n),
        width="stretch",
        alt="Horizontal bar chart of top original First Semester features ranked by summed permutation importance",
    )
    with st.expander("View aggregated 30-feature importance table"):
        agg_df = aggregate_feature_importance(imp_df)
        st.dataframe(
            agg_df,
            width="stretch",
            alt="Aggregated permutation importance across the 30 original First Semester features",
        )
else:
    st.plotly_chart(
        plot_feature_importance(imp_df, top_n=top_n),
        width="stretch",
        alt="Horizontal bar chart of top transformed First Semester features ranked by permutation importance",
    )
    with st.expander("View raw 245-feature permutation importance table"):
        st.dataframe(
            imp_df,
            width="stretch",
            alt="Raw permutation importance and standard deviation for all 245 transformed features",
        )

st.divider()
st.subheader("Academic performance patterns")
a1, a2 = st.columns(2)
with a1:
    st.plotly_chart(
        plot_metric_by_outcome(
            df,
            "Curricular units 1st sem (evaluations)",
            "1st-Semester Evaluations Attempted by Outcome",
        ),
        width="stretch",
        alt="Box plot of 1st-semester evaluations attempted across Dropout, Enrolled, and Graduate outcomes",
    )
with a2:
    st.plotly_chart(
        plot_metric_by_outcome(
            df,
            "Age at enrollment",
            "Age at Enrollment by Outcome",
        ),
        width="stretch",
        alt="Box plot of student age at enrollment across Dropout, Enrolled, and Graduate outcomes",
    )

st.divider()
st.subheader("Financial & enrollment patterns")
metric_mode = st.segmented_control(
    "Display mode for financial & enrollment charts",
    options=["Outcome Rates (%)", "Student Counts"],
    default="Outcome Rates (%)",
)
as_rate = metric_mode == "Outcome Rates (%)"

f1, f2 = st.columns(2)
with f1:
    st.plotly_chart(
        plot_binary_indicator_breakdown(
            df,
            "Tuition fees up to date",
            "Outcome by Tuition Fees Up-to-Date (0 = No, 1 = Yes)",
            as_rate=as_rate,
        ),
        width="stretch",
        alt="Grouped bar chart of student outcomes split by tuition fee payment status",
    )
with f2:
    st.plotly_chart(
        plot_binary_indicator_breakdown(
            df,
            "Scholarship holder",
            "Outcome by Scholarship Holder Status (0 = No, 1 = Yes)",
            as_rate=as_rate,
        ),
        width="stretch",
        alt="Grouped bar chart of student outcomes split by scholarship holder status",
    )

f3, f4 = st.columns(2)
with f3:
    st.plotly_chart(
        plot_binary_indicator_breakdown(
            df,
            "Debtor",
            "Outcome by Debtor Status (0 = No, 1 = Yes)",
            as_rate=as_rate,
        ),
        width="stretch",
        alt="Grouped bar chart of student outcomes split by debtor status",
    )
with f4:
    st.plotly_chart(
        plot_binary_indicator_breakdown(
            df,
            "Daytime/evening attendance",
            "Outcome by Attendance Mode (0 = Evening, 1 = Daytime)",
            as_rate=as_rate,
        ),
        width="stretch",
        alt="Grouped bar chart of student outcomes split by daytime or evening attendance",
    )
