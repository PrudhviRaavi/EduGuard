"""Overview Dashboard page."""

from __future__ import annotations

import streamlit as st

from src.artifacts import load_dataset
from src.charts import (
    plot_metric_by_outcome,
    plot_outcome_distribution,
    plot_outcome_donut,
)

st.caption(
    "Cohort-level overview of the UCI Student Dropout & Academic Success dataset "
    "(4,424 student records, 3 target classes: Dropout, Enrolled, Graduate)."
)

df = load_dataset()
total_students = len(df)
counts = df["Target"].value_counts()
dropout_n = int(counts.get("Dropout", 0))
enrolled_n = int(counts.get("Enrolled", 0))
graduate_n = int(counts.get("Graduate", 0))

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total student records", f"{total_students:,}")
col2.metric("Dropout", f"{dropout_n:,}", f"{dropout_n / total_students:.1%} of cohort")
col3.metric("Enrolled", f"{enrolled_n:,}", f"{enrolled_n / total_students:.1%} of cohort")
col4.metric("Graduate", f"{graduate_n:,}", f"{graduate_n / total_students:.1%} of cohort")

st.divider()

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(
        plot_outcome_distribution(df),
        width="stretch",
        alt="Bar chart of student counts across Dropout, Enrolled, and Graduate outcomes",
    )
with c2:
    st.plotly_chart(
        plot_outcome_donut(df),
        width="stretch",
        alt="Donut chart showing percentage share of Dropout, Enrolled, and Graduate students",
    )

st.subheader("First-semester academic performance indicators")
m1, m2, m3 = st.columns(3)
m1.metric(
    "Median 1st-sem approved units",
    f"{df['Curricular units 1st sem (approved)'].median():.0f}",
)
m2.metric(
    "Median 1st-sem grade",
    f"{df['Curricular units 1st sem (grade)'].median():.2f}",
)
m3.metric(
    "Tuition fees up to date",
    f"{(df['Tuition fees up to date'] == 1).mean():.1%}",
)

p1, p2 = st.columns(2)
with p1:
    st.plotly_chart(
        plot_metric_by_outcome(
            df,
            "Curricular units 1st sem (approved)",
            "1st-Semester Approved Units by Outcome",
        ),
        width="stretch",
        alt="Box plot comparing 1st-semester approved curricular units across Dropout, Enrolled, and Graduate outcomes",
    )
with p2:
    st.plotly_chart(
        plot_metric_by_outcome(
            df,
            "Curricular units 1st sem (grade)",
            "1st-Semester Average Grade by Outcome",
        ),
        width="stretch",
        alt="Box plot comparing 1st-semester average grades across Dropout, Enrolled, and Graduate outcomes",
    )
