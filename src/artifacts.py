"""Read-only loaders and startup verification for verified EduGuard ML artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from src.predictor import verify_pipeline_alignment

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


def _require_file(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Required {label} file is missing at '{path.relative_to(ROOT_DIR)}'."
        )
    return path


@st.cache_resource(max_entries=2)
def load_model() -> Any:
    """Load the verified original First-Semester SVM model (read-only)."""
    path = _require_file(MODEL_PATH, "trained SVM model")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load SVM model from '{path.name}': {exc}. "
            "Ensure scikit-learn==1.6.1 is installed."
        ) from exc


@st.cache_resource(max_entries=2)
def load_preprocessor() -> Any:
    """Load the verified fitted First-Semester ColumnTransformer (read-only)."""
    path = _require_file(PREPROCESSOR_PATH, "First-Semester preprocessor")
    try:
        return joblib.load(path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load preprocessor from '{path.name}': {exc}. "
            "Ensure scikit-learn==1.6.1 is installed."
        ) from exc


@st.cache_data(max_entries=4)
def load_expected_feature_names() -> list[str]:
    """Load the exact 245 transformed feature names in expected model order."""
    path = _require_file(FEATURE_NAMES_PATH, "feature names schema")
    df = pd.read_csv(path)
    if "Feature" not in df.columns:
        raise ValueError(f"Expected 'Feature' column in '{path.name}'.")
    return df["Feature"].tolist()


@st.cache_resource(max_entries=1)
def verify_startup_artifacts() -> tuple[int, tuple[str, ...]]:
    """
    Verify at startup that the SVM model, fitted preprocessor, and 245-feature
    ordering load cleanly and align without retraining.
    """
    model = load_model()
    preprocessor = load_preprocessor()
    expected_features = load_expected_feature_names()
    verify_pipeline_alignment(model, preprocessor, expected_features)
    return len(expected_features), tuple(model.classes_.tolist())


@st.cache_data(max_entries=2)
def load_phase5_summary() -> pd.DataFrame:
    """Load the Phase 5 model evaluation summary."""
    return pd.read_csv(_require_file(PHASE5_SUMMARY_PATH, "Phase 5 summary"))


@st.cache_data(max_entries=2)
def load_feature_importance() -> pd.DataFrame:
    """Load permutation feature importance scores for the 245 transformed features."""
    return pd.read_csv(_require_file(FEATURE_IMPORTANCE_PATH, "feature importance"))


@st.cache_data(max_entries=2)
def load_dataset() -> pd.DataFrame:
    """Load the UCI dataset with normalized column headers in memory."""
    df = pd.read_csv(_require_file(DATASET_PATH, "reference dataset"), sep=";")
    df.columns = df.columns.str.strip()
    return df


@st.cache_data(max_entries=2)
def load_baseline_classification_report() -> pd.DataFrame:
    """Load Phase 5 Baseline SVM per-class classification report."""
    df = pd.read_csv(_require_file(BASELINE_REPORT_PATH, "Baseline classification report"), index_col=0)
    df.index.name = "Class / Average"
    return df.reset_index()


@st.cache_data(max_entries=2)
def load_tuned_classification_report() -> pd.DataFrame:
    """Load Phase 5 Tuned SVM per-class classification report."""
    df = pd.read_csv(_require_file(TUNED_REPORT_PATH, "Tuned classification report"), index_col=0)
    df.index.name = "Class / Average"
    return df.reset_index()


@st.cache_data(max_entries=2)
def load_baseline_vs_tuned_comparison() -> pd.DataFrame:
    """Load Phase 5 Baseline vs. Tuned SVM aggregate metric comparison."""
    return pd.read_csv(_require_file(BASELINE_VS_TUNED_PATH, "Baseline vs. Tuned comparison"))


@st.cache_data(max_entries=2)
def load_dropout_detection_comparison() -> pd.DataFrame:
    """Load Phase 5 Dropout-class detection comparison between Baseline and Tuned SVM."""
    return pd.read_csv(_require_file(DROPOUT_COMPARISON_PATH, "Dropout detection comparison"))


@st.cache_data(max_entries=2)
def load_test_predictions() -> pd.DataFrame:
    """Load the 885 held-out test set predictions (Actual, Baseline Prediction, Tuned Prediction)."""
    return pd.read_csv(_require_file(TEST_PREDICTIONS_PATH, "Phase 5 test predictions"))
