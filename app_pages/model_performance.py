"""Model Performance page."""

from __future__ import annotations

import ast

import pandas as pd
import streamlit as st

from src.artifacts import (
    load_baseline_classification_report,
    load_baseline_vs_tuned_comparison,
    load_dropout_detection_comparison,
    load_expected_feature_names,
    load_model,
    load_phase5_summary,
    load_preprocessor,
    load_test_predictions,
    load_tuned_classification_report,
)
from src.charts import plot_confusion_matrix, plot_model_comparison

st.caption(
    "Phase 5 held-out test evaluation results (n = 885) and verified specifications for "
    "the selected Baseline Support Vector Machine (First Semester scenario)."
)

summary_df = load_phase5_summary()
comparison_df = load_baseline_vs_tuned_comparison()
dropout_comp_df = load_dropout_detection_comparison()
baseline_report_df = load_baseline_classification_report()
tuned_report_df = load_tuned_classification_report()
test_preds_df = load_test_predictions()
model = load_model()
preprocessor = load_preprocessor()
expected_features = load_expected_feature_names()

lookup = dict(zip(summary_df["Item"], summary_df["Result"]))
baseline_row = comparison_df[comparison_df["Model"] == "Baseline SVM"].iloc[0]
tuned_row = comparison_df[comparison_df["Model"] == "Tuned SVM"].iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Test Accuracy (Baseline)", f"{float(baseline_row['Accuracy']):.2%}")
k2.metric("Balanced Accuracy (Baseline)", f"{float(baseline_row['Balanced Accuracy']):.2%}")
k3.metric("Baseline Test Macro F1", f"{float(baseline_row['Macro F1']):.2%}")
k4.metric("Tuned Test Macro F1", f"{float(tuned_row['Macro F1']):.2%}")

st.success(
    "The **Baseline SVM** was retained over the Tuned SVM because it achieved a higher "
    f"held-out Test Macro F1 (**{float(baseline_row['Macro F1']):.2%}** vs. **{float(tuned_row['Macro F1']):.2%}**) "
    f"and higher Test Accuracy (**{float(baseline_row['Accuracy']):.2%}** vs. **{float(tuned_row['Accuracy']):.2%}**).",
    title="Model Selection Decision (Phase 5)",
)

c_comp, c_cm = st.columns(2)
with c_comp:
    st.plotly_chart(
        plot_model_comparison(summary_df),
        width="stretch",
        alt="Grouped bar chart comparing Baseline SVM and Tuned SVM Macro F1 on Test and CV splits",
    )
with c_cm:
    cm_model = st.segmented_control(
        "Confusion matrix model",
        options=["Baseline SVM (Selected)", "Tuned SVM"],
        default="Baseline SVM (Selected)",
    )
    pred_col = "Baseline Prediction" if cm_model == "Baseline SVM (Selected)" else "Tuned Prediction"
    st.plotly_chart(
        plot_confusion_matrix(
            test_preds_df,
            pred_col=pred_col,
            title=f"Held-Out Test Confusion Matrix — {cm_model} (n = {len(test_preds_df)})",
        ),
        width="stretch",
        alt=f"Confusion matrix of actual vs predicted outcomes on 885 held-out test records for {cm_model}",
    )

st.subheader("Baseline vs. Tuned SVM held-out test comparison")
st.dataframe(
    comparison_df,
    width="stretch",
    alt="Comparison of Accuracy, Balanced Accuracy, Macro Precision, Macro Recall, and Macro F1 for Baseline vs Tuned SVM",
)

rep1, rep2 = st.columns(2)
with rep1:
    st.subheader("Baseline SVM classification report (Test, n = 885)")
    st.dataframe(
        baseline_report_df,
        width="stretch",
        alt="Per-class precision, recall, F1-score, and support for Baseline SVM on held-out test set",
    )
with rep2:
    st.subheader("Dropout detection comparison (Test)")
    st.dataframe(
        dropout_comp_df,
        width="stretch",
        alt="Dropout class precision, recall, and F1 comparison between Baseline SVM and Tuned SVM",
    )
    with st.expander("View Tuned SVM full classification report"):
        st.dataframe(
            tuned_report_df,
            width="stretch",
            alt="Per-class precision, recall, F1-score, and support for Tuned SVM on held-out test set",
        )

st.divider()
spec1, spec2 = st.columns(2)
with spec1:
    st.subheader("Verified Baseline SVM specifications")
    spec_df = pd.DataFrame(
        [
            {"Property": "Estimator", "Value": type(model).__name__},
            {"Property": "Kernel / C / Gamma", "Value": f"{model.kernel} / C={model.C} / gamma={model.gamma}"},
            {"Property": "Class Weight", "Value": str(model.class_weight)},
            {"Property": "Decision Function Shape", "Value": str(model.decision_function_shape)},
            {"Property": "Probability Calibration", "Value": f"{model.probability} (uses predict() & decision_function())"},
            {"Property": "Raw Input Features", "Value": str(preprocessor.n_features_in_)},
            {"Property": "Transformed Dense Features", "Value": str(len(expected_features))},
            {"Property": "Target Classes", "Value": ", ".join(model.classes_.tolist())},
        ]
    )
    st.dataframe(
        spec_df,
        width="stretch",
        alt="Verified Baseline SVM model and preprocessor configuration specifications",
    )

with spec2:
    st.subheader("Tuned SVM parameters & decision score mechanics")
    raw_tuned = lookup.get("Best Tuned Parameters", "{}")
    try:
        tuned_dict = ast.literal_eval(str(raw_tuned))
        tuned_params_df = pd.DataFrame(
            [{"Hyperparameter": k, "Tuned Value": str(v)} for k, v in tuned_dict.items()]
        )
    except Exception:
        tuned_params_df = pd.DataFrame([{"Hyperparameter": "Parameters", "Tuned Value": str(raw_tuned)}])
    st.dataframe(
        tuned_params_df,
        width="stretch",
        alt="Formatted hyperparameters for the Tuned SVM from Phase 5",
    )
    st.info(
        "With `decision_function_shape='ovr'` and `probability=False`, the SVM computes one "
        "signed margin score per class (`Dropout`, `Enrolled`, `Graduate`). `predict()` selects "
        "the class with the highest One-vs-Rest decision score. These scores reflect distance from "
        "class hyperplanes—they are **not** calibrated probabilities.",
        title="How SVM One-vs-Rest Decision Scores Work",
    )
