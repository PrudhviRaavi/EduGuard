"""Batch Student Assessment page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.artifacts import (
    load_dataset,
    load_expected_feature_names,
    load_model,
    load_preprocessor,
)
from src.charts import CLASS_ORDER, plot_outcome_distribution
from src.predictor import predict_students
from src.validation import build_feature_schema, validate_batch_dataframe

PREVIEW_ROW_LIMIT = 500
CHUNK_SIZE = 1000
MAX_UPLOAD_MB = 25
MAX_BATCH_ROWS = 50_000

st.caption(
    "Upload a CSV file containing First Semester student records to validate the schema "
    "and generate batch SVM predictions."
)

model = load_model()
preprocessor = load_preprocessor()
expected_features = load_expected_feature_names()
dataset = load_dataset()
schema = build_feature_schema(preprocessor, dataset)

with st.container(border=True):
    st.subheader("CSV schema & template")
    st.markdown(
        f"The uploaded CSV must include all **{len(schema.input_features)}** First Semester columns "
        "(column whitespace such as trailing tabs is normalized automatically)."
    )
    sample_template = dataset[schema.input_features].head(10)
    st.download_button(
        "Download sample 10-row First Semester CSV",
        data=sample_template.to_csv(index=False).encode("utf-8"),
        file_name="eduguard_sample_first_semester.csv",
        mime="text/csv",
        icon=":material/download:",
    )

uploaded_file = st.file_uploader(
    "Upload student records CSV",
    type=["csv"],
    help=f"Supports comma- or semicolon-delimited CSV files up to {MAX_UPLOAD_MB} MB ({MAX_BATCH_ROWS:,} rows max).",
)

if uploaded_file is None:
    st.info(
        "Upload a CSV file above to validate student records and run batch predictions.",
        title="No file uploaded yet",
    )
else:
    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > MAX_UPLOAD_MB:
        st.error(
            f"Uploaded file is {file_size_mb:.2f} MB, exceeding the {MAX_UPLOAD_MB} MB limit.",
            title="File Size Limit Exceeded",
        )
        st.stop()

    sep = st.segmented_control(
        "CSV delimiter",
        options=["Auto-detect", "Comma (,)", "Semicolon (;)"],
        default="Auto-detect",
    )
    try:
        uploaded_file.seek(0)
        if sep == "Comma (,)":
            raw_df = pd.read_csv(uploaded_file, sep=",")
        elif sep == "Semicolon (;)":
            raw_df = pd.read_csv(uploaded_file, sep=";")
        else:
            raw_df = pd.read_csv(uploaded_file, sep=None, engine="python")
    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV file is empty.", title="Empty CSV File")
        st.stop()
    except Exception as exc:
        st.error(f"Could not parse the uploaded CSV file: {exc}", title="CSV Parse Error")
        st.stop()

    if len(raw_df) > MAX_BATCH_ROWS:
        st.error(
            f"Uploaded CSV contains {len(raw_df):,} rows, exceeding the {MAX_BATCH_ROWS:,}-row batch limit.",
            title="Batch Row Limit Exceeded",
        )
        st.stop()

    aligned_df, errors, warnings = validate_batch_dataframe(raw_df, schema)
    for warn in warnings:
        st.warning(warn, title="Batch Validation Notice")

    if errors:
        for err in errors:
            st.error(err, title="Validation Error")
        st.stop()

    assert aligned_df is not None
    progress_bar = st.progress(0.0, text="Running First-Semester preprocessing and SVM inference...")
    try:
        result = predict_students(
            aligned_df,
            model,
            preprocessor,
            expected_features,
            chunk_size=CHUNK_SIZE,
            progress_callback=lambda frac: progress_bar.progress(
                frac, text=f"Processed {int(frac * len(aligned_df)):,} / {len(aligned_df):,} records..."
            ),
        )
    finally:
        progress_bar.empty()

    output_df = raw_df.copy()
    output_df.columns = output_df.columns.str.strip()
    output_df["Predicted Outcome"] = result.predictions
    for col in result.decision_scores.columns:
        output_df[col] = result.decision_scores[col].round(4).values

    st.success(
        f"Successfully predicted outcomes for **{len(output_df):,}** student records "
        f"using {result.transformed_feature_count} transformed features.",
        title="Batch Prediction Complete",
    )

    pred_counts = pd.Series(result.predictions).value_counts()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Records processed", f"{len(output_df):,}")
    m2.metric("Predicted Dropout", f"{int(pred_counts.get('Dropout', 0)):,}")
    m3.metric("Predicted Enrolled", f"{int(pred_counts.get('Enrolled', 0)):,}")
    m4.metric("Predicted Graduate", f"{int(pred_counts.get('Graduate', 0)):,}")

    st.plotly_chart(
        plot_outcome_distribution(
            output_df,
            target_col="Predicted Outcome",
            title="Predicted Outcome Distribution (Uploaded Batch)",
        ),
        width="stretch",
        alt="Bar chart of predicted student outcomes for the uploaded batch CSV",
    )

    selected_outcomes = st.pills(
        "Filter preview by predicted outcome",
        options=CLASS_ORDER,
        selection_mode="multi",
        default=CLASS_ORDER,
    )
    active_outcomes = selected_outcomes if selected_outcomes else CLASS_ORDER
    filtered_output = output_df[output_df["Predicted Outcome"].isin(active_outcomes)]

    st.caption(
        f"Showing **{min(len(filtered_output), PREVIEW_ROW_LIMIT):,}** of **{len(filtered_output):,}** "
        f"filtered records ({len(output_df):,} total in uploaded batch; interactive preview capped at {PREVIEW_ROW_LIMIT:,} rows)."
    )
    st.dataframe(
        filtered_output.head(PREVIEW_ROW_LIMIT),
        width="stretch",
        alt="Batch prediction results table with predicted outcomes and SVM decision scores",
    )

    st.download_button(
        "Download complete prediction results CSV",
        data=output_df.to_csv(index=False).encode("utf-8"),
        file_name="eduguard_batch_predictions.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
    )
