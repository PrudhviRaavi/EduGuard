"""Read-only loaders for verified EduGuard ML artifacts and Phase 5 evaluation files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PHASE5_RESULTS_DIR = ROOT_DIR / "models" / "EduGuard_Phase5_Results"

MODEL_PATH = ARTIFACTS_DIR / "baseline_best_model.joblib"
PREPROCESSOR_PATH = ARTIFACTS_DIR / "first_semester_preprocessor.joblib"
FEATURE_NAMES_PATH = ARTIFACTS_DIR / "first_semester_feature_names.csv"
PHASE5_SUMMARY_PATH = ARTIFACTS_DIR / "phase5_summary.csv"
FEATURE_IMPORTANCE_PATH = ARTIFACTS_DIR / "feature_importance.csv"
DATASET_PATH = ARTIFACTS_DIR / "data.csv"

BASELINE_REPORT_PATH = PHASE5_RESULTS_DIR / "baseline_classification_report.csv"
TUNED_REPORT_PATH = PHASE5_RESULTS_DIR / "tuned_classification_report.csv"
BASELINE_VS_TUNED_PATH = PHASE5_RESULTS_DIR / "baseline_vs_tuned_comparison.csv"
DROPOUT_COMPARISON_PATH = PHASE5_RESULTS_DIR / "dropout_detection_comparison.csv"
TEST_PREDICTIONS_PATH = PHASE5_RESULTS_DIR / "test_predictions.csv"


@st.cache_resource(max_entries=2)
def load_model() -> Any:
    """Load the verified original First-Semester SVM model (read-only)."""
    return joblib.load(MODEL_PATH)


@st.cache_resource(max_entries=2)
def load_preprocessor() -> Any:
    """Load the verified fitted First-Semester ColumnTransformer (read-only)."""
    return joblib.load(PREPROCESSOR_PATH)


@st.cache_data(max_entries=4)
def load_expected_feature_names() -> list[str]:
    """Load the exact 245 transformed feature names in expected model order."""
    df = pd.read_csv(FEATURE_NAMES_PATH)
    return df["Feature"].tolist()


@st.cache_data(max_entries=2)
def load_phase5_summary() -> pd.DataFrame:
    """Load the Phase 5 model evaluation summary."""
    return pd.read_csv(PHASE5_SUMMARY_PATH)


@st.cache_data(max_entries=2)
def load_feature_importance() -> pd.DataFrame:
    """Load permutation feature importance scores for the 245 transformed features."""
    return pd.read_csv(FEATURE_IMPORTANCE_PATH)


@st.cache_data(max_entries=2)
def load_dataset() -> pd.DataFrame:
    """Load the UCI dataset with normalized column headers in memory."""
    df = pd.read_csv(DATASET_PATH, sep=";")
    df.columns = df.columns.str.strip()
    return df


@st.cache_data(max_entries=2)
def load_baseline_classification_report() -> pd.DataFrame:
    """Load Phase 5 Baseline SVM per-class classification report."""
    df = pd.read_csv(BASELINE_REPORT_PATH, index_col=0)
    df.index.name = "Class / Average"
    return df.reset_index()


@st.cache_data(max_entries=2)
def load_tuned_classification_report() -> pd.DataFrame:
    """Load Phase 5 Tuned SVM per-class classification report."""
    df = pd.read_csv(TUNED_REPORT_PATH, index_col=0)
    df.index.name = "Class / Average"
    return df.reset_index()


@st.cache_data(max_entries=2)
def load_baseline_vs_tuned_comparison() -> pd.DataFrame:
    """Load Phase 5 Baseline vs. Tuned SVM aggregate metric comparison."""
    return pd.read_csv(BASELINE_VS_TUNED_PATH)


@st.cache_data(max_entries=2)
def load_dropout_detection_comparison() -> pd.DataFrame:
    """Load Phase 5 Dropout-class detection comparison between Baseline and Tuned SVM."""
    return pd.read_csv(DROPOUT_COMPARISON_PATH)


@st.cache_data(max_entries=2)
def load_test_predictions() -> pd.DataFrame:
    """Load the 885 held-out test set predictions (Actual, Baseline Prediction, Tuned Prediction)."""
    return pd.read_csv(TEST_PREDICTIONS_PATH)
