"""Input schema derivation, column normalization, and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class FeatureSchema:
    """Schema derived directly from the fitted preprocessor and dataset."""

    input_features: list[str]
    categorical_features: list[str]
    numerical_features: list[str]
    categorical_options: dict[str, list[Any]]
    numerical_bounds: dict[str, dict[str, float]]


def build_feature_schema(preprocessor: Any, dataset: pd.DataFrame) -> FeatureSchema:
    """Derive exact input columns, observed options, and numeric bounds without inventing values."""
    input_features = list(preprocessor.feature_names_in_)
    categorical_features: list[str] = []
    numerical_features: list[str] = []

    for name, _, cols in preprocessor.transformers_:
        if "cat" in name.lower():
            categorical_features.extend(list(cols))
        elif "num" in name.lower():
            numerical_features.extend(list(cols))

    categorical_options: dict[str, list[Any]] = {}
    for col in categorical_features:
        unique_vals = sorted(dataset[col].dropna().unique().tolist())
        categorical_options[col] = [
            int(v) if isinstance(v, (int,)) or (isinstance(v, float) and v.is_integer()) else v
            for v in unique_vals
        ]

    numerical_bounds: dict[str, dict[str, float]] = {}
    for col in numerical_features:
        series = pd.to_numeric(dataset[col], errors="coerce").dropna()
        numerical_bounds[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "is_int": bool(pd.api.types.is_integer_dtype(dataset[col])),
        }

    return FeatureSchema(
        input_features=input_features,
        categorical_features=categorical_features,
        numerical_features=numerical_features,
        categorical_options=categorical_options,
        numerical_bounds=numerical_bounds,
    )


def validate_academic_consistency(student_row: dict[str, Any]) -> list[str]:
    """
    Check cross-field First Semester academic consistency without altering student inputs.

    Returns a list of human-readable warning messages.
    """
    warnings: list[str] = []

    enrolled = float(student_row.get("Curricular units 1st sem (enrolled)", 0))
    approved = float(student_row.get("Curricular units 1st sem (approved)", 0))
    evals = float(student_row.get("Curricular units 1st sem (evaluations)", 0))
    no_evals = float(student_row.get("Curricular units 1st sem (without evaluations)", 0))
    grade = float(student_row.get("Curricular units 1st sem (grade)", 0))

    if approved > enrolled:
        warnings.append(
            f"Approved 1st-semester units ({int(approved)}) exceed enrolled units ({int(enrolled)})."
        )
    if approved > evals and evals > 0:
        warnings.append(
            f"Approved 1st-semester units ({int(approved)}) exceed evaluations attempted ({int(evals)})."
        )
    elif approved > 0 and evals == 0:
        warnings.append(
            f"Approved 1st-semester units ({int(approved)}) is positive while evaluations attempted is 0."
        )
    if no_evals > enrolled:
        warnings.append(
            f"Units without evaluations ({int(no_evals)}) exceed enrolled units ({int(enrolled)})."
        )
    if grade > 0 and approved == 0 and evals == 0:
        warnings.append(
            f"A positive 1st-semester grade ({grade:.2f}) was entered with 0 evaluations and 0 approved units."
        )
    if approved > 0 and grade == 0:
        warnings.append(
            f"Approved 1st-semester units ({int(approved)}) is positive while 1st-semester grade is 0.00."
        )

    return warnings


def validate_batch_dataframe(
    raw_df: pd.DataFrame,
    schema: FeatureSchema,
) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    """
    Validate and align an uploaded batch CSV dataframe.

    Returns (aligned_df, errors, warnings).
    """
    errors: list[str] = []
    warnings: list[str] = []

    if raw_df is None or raw_df.empty:
        return None, ["The uploaded CSV file contains no student records."], warnings

    df = raw_df.copy()
    df.columns = df.columns.str.strip()

    missing_cols = [col for col in schema.input_features if col not in df.columns]
    if missing_cols:
        errors.append(
            f"Missing {len(missing_cols)} required First Semester column(s): "
            + ", ".join(missing_cols[:10])
            + ("..." if len(missing_cols) > 10 else "")
        )
        return None, errors, warnings

    extra_cols = [col for col in df.columns if col not in schema.input_features]
    if extra_cols:
        warnings.append(
            f"Ignored {len(extra_cols)} non-model column(s) during prediction (e.g., {', '.join(extra_cols[:4])})."
        )

    aligned = df[schema.input_features].copy()

    for col in schema.numerical_features:
        coerced = pd.to_numeric(aligned[col], errors="coerce")
        invalid_count = int(coerced.isna().sum() - aligned[col].isna().sum())
        if invalid_count > 0:
            errors.append(
                f"Column '{col}' has {invalid_count} non-numeric value(s) that could not be parsed."
            )
        aligned[col] = coerced

    unseen_cat_details: list[str] = []
    for col in schema.categorical_features:
        try:
            aligned[col] = pd.to_numeric(aligned[col])
        except (ValueError, TypeError):
            pass

        known_vals = set(schema.categorical_options.get(col, []))
        if known_vals:
            non_null = aligned[col].dropna()
            normalized_vals = [
                int(v) if isinstance(v, float) and v.is_integer() else v
                for v in non_null.tolist()
            ]
            unseen_vals = sorted({str(v) for v in normalized_vals if v not in known_vals})
            if unseen_vals:
                unseen_cat_details.append(
                    f"{col} ({', '.join(unseen_vals[:3])}{'...' if len(unseen_vals) > 3 else ''})"
                )

    if errors:
        return None, errors, warnings

    if unseen_cat_details:
        warnings.append(
            "Unseen categorical code(s) detected (encoded as all-zeros by OneHotEncoder): "
            + "; ".join(unseen_cat_details[:5])
            + ("..." if len(unseen_cat_details) > 5 else "")
        )

    missing_cell_counts = aligned.isna().sum()
    cols_with_nulls = missing_cell_counts[missing_cell_counts > 0]
    if not cols_with_nulls.empty:
        warnings.append(
            "Some rows contain missing values; the fitted preprocessor's imputer will handle them: "
            + ", ".join(f"{col} ({int(cnt)})" for col, cnt in cols_with_nulls.items()[:5])
        )

    return aligned, errors, warnings
