"""Explainable assessment summaries and supportive intervention suggestions."""

from __future__ import annotations

from typing import Any

import pandas as pd


def build_student_assessment_summary(
    student_row: dict[str, Any],
    predicted_class: str,
    dataset: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """
    Generate grounded observations and supportive intervention suggestions
    based on the student's actual First Semester inputs and dataset medians.
    """
    observations: list[str] = []
    interventions: list[str] = []

    enrolled = float(student_row.get("Curricular units 1st sem (enrolled)", 0))
    approved = float(student_row.get("Curricular units 1st sem (approved)", 0))
    grade = float(student_row.get("Curricular units 1st sem (grade)", 0))
    evals = float(student_row.get("Curricular units 1st sem (evaluations)", 0))
    no_evals = float(student_row.get("Curricular units 1st sem (without evaluations)", 0))
    tuition_ok = int(student_row.get("Tuition fees up to date", 1))
    debtor = int(student_row.get("Debtor", 0))
    scholarship = int(student_row.get("Scholarship holder", 0))

    med_approved = float(dataset["Curricular units 1st sem (approved)"].median())
    med_grade = float(dataset["Curricular units 1st sem (grade)"].median())

    pass_rate = (approved / enrolled) if enrolled > 0 else 0.0

    observations.append(
        f"1st Semester unit completion: **{int(approved)}/{int(enrolled)}** approved "
        f"({pass_rate:.0%} pass rate; cohort median approved: {med_approved:.0f})."
    )
    observations.append(
        f"1st Semester grade average: **{grade:.2f}** (cohort median: {med_grade:.2f})."
    )
    observations.append(
        f"Evaluations attempted: **{int(evals)}** (without evaluations: **{int(no_evals)}**)."
    )

    fin_flags: list[str] = []
    if tuition_ok == 0:
        fin_flags.append("tuition fees not up to date (0)")
    else:
        fin_flags.append("tuition fees up to date (1)")
    if debtor == 1:
        fin_flags.append("marked as debtor (1)")
    if scholarship == 1:
        fin_flags.append("scholarship holder (1)")
    observations.append("Financial status: " + ", ".join(fin_flags) + ".")

    # Supportive intervention suggestions grounded in observed indicators
    if enrolled > 0 and pass_rate < 0.5:
        interventions.append(
            "Schedule an early academic advising check-in to review 1st-semester course load and prerequisite readiness."
        )
    if grade > 0 and grade < med_grade:
        interventions.append(
            "Connect the student with peer tutoring or subject-specific learning support labs to strengthen core coursework."
        )
    elif grade == 0 and enrolled > 0:
        interventions.append(
            "Follow up on zero recorded 1st-semester grade despite enrolled units to verify attendance or assessment participation."
        )
    if no_evals > 0:
        interventions.append(
            "Check barriers to exam/evaluation participation (scheduling conflicts, health, or disengagement) for units without evaluations."
        )
    if tuition_ok == 0 or debtor == 1:
        interventions.append(
            "Refer to Financial Aid / Student Accounts to explore installment plans, emergency bursaries, or tuition support."
        )
    if predicted_class == "Dropout" and not interventions:
        interventions.append(
            "Assign proactive mentor outreach to identify non-academic or transition challenges early in the term."
        )
    elif predicted_class == "Enrolled":
        interventions.append(
            "Maintain periodic mid-semester progress monitoring to support momentum toward timely degree completion."
        )
    elif predicted_class == "Graduate" and not interventions:
        interventions.append(
            "Student indicators align with strong 1st-semester progression; continue standard academic advising."
        )

    return observations, interventions
