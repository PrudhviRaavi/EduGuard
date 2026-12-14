"""Real ML inference pipeline for EduGuard using verified First-Semester SVM artifacts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

EXPECTED_FEATURE_COUNT = 245
ALLOWED_CLASSES = ("Dropout", "Enrolled", "Graduate")


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output without fabricated probabilities."""

    predictions: list[str]
    decision_scores: pd.DataFrame
    transformed_feature_count: int
    classes: list[str]


def verify_pipeline_alignment(
    model: Any,
    preprocessor: Any,
    expected_feature_names: list[str],
) -> None:
    """Verify the loaded model, preprocessor, and 245-feature schema align exactly."""
    if getattr(model, "n_features_in_", None) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Model expects {getattr(model, 'n_features_in_', None)} features, expected {EXPECTED_FEATURE_COUNT}."
        )
    pre_out = list(preprocessor.get_feature_names_out())
    if len(pre_out) != EXPECTED_FEATURE_COUNT or pre_out != expected_feature_names:
        raise ValueError("Preprocessor output feature names/order do not match first_semester_feature_names.csv.")
    model_classes = tuple(model.classes_.tolist())
    if set(model_classes) != set(ALLOWED_CLASSES):
        raise ValueError(f"Unexpected model classes: {model_classes}")


def predict_students(
    input_df: pd.DataFrame,
    model: Any,
    preprocessor: Any,
    expected_feature_names: list[str],
    chunk_size: int = 1000,
    progress_callback: Callable[[float], None] | None = None,
) -> PredictionResult:
    """
    Transform First Semester student inputs, convert sparse matrix to dense,
    verify 245-feature alignment, and run SVM predict() + decision_function().

    Supports chunked inference for large batches via `chunk_size` and `progress_callback`.
    """
    verify_pipeline_alignment(model, preprocessor, expected_feature_names)

    ordered_cols = list(preprocessor.feature_names_in_)
    aligned = input_df[ordered_cols].copy()
    total_rows = len(aligned)
    classes = model.classes_.tolist()

    if total_rows == 0:
        empty_scores = pd.DataFrame(columns=[f"Decision Score ({cls})" for cls in classes])
        return PredictionResult(
            predictions=[],
            decision_scores=empty_scores,
            transformed_feature_count=EXPECTED_FEATURE_COUNT,
            classes=classes,
        )

    all_preds: list[str] = []
    score_chunks: list[np.ndarray] = []

    for start in range(0, total_rows, max(1, chunk_size)):
        end = min(start + max(1, chunk_size), total_rows)
        chunk = aligned.iloc[start:end]

        transformed = preprocessor.transform(chunk)
        dense = transformed.toarray() if sparse.issparse(transformed) else np.asarray(transformed, dtype=float)

        if dense.shape[1] != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Transformed feature count {dense.shape[1]} does not match expected {EXPECTED_FEATURE_COUNT}."
            )

        all_preds.extend(model.predict(dense).tolist())
        score_chunks.append(model.decision_function(dense))

        if progress_callback is not None:
            progress_callback(end / total_rows)

    stacked_scores = np.vstack(score_chunks)
    score_df = pd.DataFrame(stacked_scores, columns=[f"Decision Score ({cls})" for cls in classes])
    return PredictionResult(
        predictions=all_preds,
        decision_scores=score_df,
        transformed_feature_count=EXPECTED_FEATURE_COUNT,
        classes=classes,
    )
