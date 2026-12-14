"""Plotly chart builders and feature-aggregation helpers for EduGuard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix

CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]

CLASS_COLORS = {
    "Dropout": "#DC2626",
    "Enrolled": "#D97706",
    "Graduate": "#059669",
}


def clean_feature_label(raw_name: str) -> str:
    """Remove technical transformer prefixes for cleaner chart labels."""
    if raw_name.startswith("numerical__"):
        return raw_name[len("numerical__") :]
    if raw_name.startswith("categorical__"):
        rest = raw_name[len("categorical__") :]
        if "_" in rest:
            base, code = rest.rsplit("_", 1)
            return f"{base} = {code}"
        return rest
    return raw_name


def extract_original_feature_name(raw_name: str) -> str:
    """Map a transformed 245-feature name back to one of the 30 original First Semester features."""
    if raw_name.startswith("numerical__"):
        return raw_name[len("numerical__") :]
    if raw_name.startswith("categorical__"):
        rest = raw_name[len("categorical__") :]
        return rest.rsplit("_", 1)[0] if "_" in rest else rest
    return raw_name


def aggregate_feature_importance(imp_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 245 permutation importance values into the 30 original First Semester features."""
    grouped = imp_df.copy()
    grouped["Original Feature"] = grouped["Feature"].map(extract_original_feature_name)
    agg = (
        grouped.groupby("Original Feature", as_index=False)
        .agg(
            Total_Importance=("Importance", "sum"),
            Encoded_Columns=("Feature", "count"),
        )
        .sort_values("Total_Importance", ascending=False)
        .reset_index(drop=True)
    )
    return agg


def _apply_clean_layout(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=16, t=44, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.2)")
    return fig


def plot_outcome_distribution(
    df: pd.DataFrame,
    target_col: str = "Target",
    title: str = "Student Outcome Distribution",
) -> go.Figure:
    counts = (
        df[target_col]
        .value_counts()
        .reindex(CLASS_ORDER, fill_value=0)
        .reset_index()
    )
    counts.columns = ["Outcome", "Students"]
    fig = px.bar(
        counts,
        x="Outcome",
        y="Students",
        color="Outcome",
        color_discrete_map=CLASS_COLORS,
        category_orders={"Outcome": CLASS_ORDER},
        text="Students",
        title=title,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False)
    return _apply_clean_layout(fig, height=360)


def plot_outcome_donut(
    df: pd.DataFrame,
    target_col: str = "Target",
    title: str = "Outcome Share",
) -> go.Figure:
    counts = (
        df[target_col]
        .value_counts()
        .reindex(CLASS_ORDER, fill_value=0)
        .reset_index()
    )
    counts.columns = ["Outcome", "Students"]
    fig = px.pie(
        counts,
        names="Outcome",
        values="Students",
        color="Outcome",
        color_discrete_map=CLASS_COLORS,
        category_orders={"Outcome": CLASS_ORDER},
        hole=0.52,
        title=title,
    )
    fig.update_traces(textinfo="percent+label", sort=False)
    return _apply_clean_layout(fig, height=360)


def plot_metric_by_outcome(
    df: pd.DataFrame,
    metric_col: str,
    title: str,
    outcome_col: str = "Target",
) -> go.Figure:
    fig = px.box(
        df,
        x=outcome_col,
        y=metric_col,
        color=outcome_col,
        color_discrete_map=CLASS_COLORS,
        category_orders={outcome_col: CLASS_ORDER},
        title=title,
    )
    fig.update_layout(showlegend=False)
    return _apply_clean_layout(fig, height=370)


def plot_binary_indicator_breakdown(
    df: pd.DataFrame,
    indicator_col: str,
    title: str,
    outcome_col: str = "Target",
    as_rate: bool = False,
) -> go.Figure:
    grouped = (
        df.groupby([indicator_col, outcome_col], dropna=False)
        .size()
        .reset_index(name="Students")
    )
    if as_rate:
        totals = grouped.groupby(indicator_col)["Students"].transform("sum")
        grouped["Value"] = (grouped["Students"] / totals) * 100.0
        y_col = "Value"
        y_title = "Outcome Rate (%)"
    else:
        grouped["Value"] = grouped["Students"]
        y_col = "Value"
        y_title = "Students"

    grouped[indicator_col] = grouped[indicator_col].astype(str)
    fig = px.bar(
        grouped,
        x=indicator_col,
        y=y_col,
        color=outcome_col,
        color_discrete_map=CLASS_COLORS,
        category_orders={outcome_col: CLASS_ORDER},
        barmode="group",
        title=title,
        labels={y_col: y_title},
        hover_data={"Students": True, "Value": ":.1f" if as_rate else True},
    )
    return _apply_clean_layout(fig, height=360)


def plot_feature_importance(imp_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    top = imp_df.sort_values("Importance", ascending=False).head(top_n).copy()
    top["Display Feature"] = top["Feature"].map(clean_feature_label)
    top = top.iloc[::-1]
    fig = px.bar(
        top,
        x="Importance",
        y="Display Feature",
        error_x="Standard Deviation",
        orientation="h",
        title=f"Top {top_n} Transformed Features (Permutation Importance)",
        color="Importance",
        color_continuous_scale="Blues",
        hover_data={"Feature": True, "Importance": ":.5f", "Standard Deviation": ":.5f"},
    )
    fig.update_layout(coloraxis_showscale=False, yaxis_title=None)
    return _apply_clean_layout(fig, height=max(360, 28 * top_n + 80))


def plot_grouped_feature_importance(imp_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    agg = aggregate_feature_importance(imp_df).head(top_n).iloc[::-1]
    fig = px.bar(
        agg,
        x="Total_Importance",
        y="Original Feature",
        orientation="h",
        title=f"Top {top_n} Original First-Semester Features (Summed Permutation Importance)",
        color="Total_Importance",
        color_continuous_scale="Teal",
        labels={"Total_Importance": "Summed Importance"},
        hover_data={"Encoded_Columns": True, "Total_Importance": ":.5f"},
    )
    fig.update_layout(coloraxis_showscale=False, yaxis_title=None)
    return _apply_clean_layout(fig, height=max(360, 28 * top_n + 80))


def plot_decision_scores(scores_dict: dict[str, float]) -> go.Figure:
    ordered_classes = [cls for cls in CLASS_ORDER if cls in scores_dict]
    score_df = pd.DataFrame(
        {
            "Class": ordered_classes,
            "Decision Score": [scores_dict[cls] for cls in ordered_classes],
        }
    )
    fig = px.bar(
        score_df,
        x="Class",
        y="Decision Score",
        color="Class",
        color_discrete_map=CLASS_COLORS,
        category_orders={"Class": CLASS_ORDER},
        text=score_df["Decision Score"].round(3),
        title="SVM One-vs-Rest Decision Function Scores (Raw Margins, Not Probabilities)",
    )
    fig.update_traces(textposition="outside")
    fig.add_hline(y=0, line_dash="dash", line_color="#64748B")
    fig.update_layout(showlegend=False)
    return _apply_clean_layout(fig, height=340)


def plot_model_comparison(summary_df: pd.DataFrame) -> go.Figure:
    lookup = dict(zip(summary_df["Item"], summary_df["Result"]))
    rows = [
        {"Model": "Baseline SVM (Selected)", "Split": "Test Macro F1", "Score": float(lookup["Baseline Test Macro F1"]) * 100},
        {"Model": "Tuned SVM", "Split": "Test Macro F1", "Score": float(lookup["Tuned Test Macro F1"]) * 100},
        {"Model": "Baseline SVM (Selected)", "Split": "CV Macro F1", "Score": float(lookup["Baseline CV Macro F1"]) * 100},
        {"Model": "Tuned SVM", "Split": "CV Macro F1", "Score": float(lookup["Tuned CV Macro F1"]) * 100},
    ]
    comp_df = pd.DataFrame(rows)
    fig = px.bar(
        comp_df,
        x="Split",
        y="Score",
        color="Model",
        barmode="group",
        text=comp_df["Score"].map(lambda v: f"{v:.2f}%"),
        title="Baseline vs. Tuned SVM Macro F1 Comparison (Phase 5)",
        color_discrete_sequence=["#1D4ED8", "#94A3B8"],
    )
    fig.update_traces(textposition="outside")
    fig.update_yaxes(range=[0, 85], title="Macro F1 (%)")
    return _apply_clean_layout(fig, height=360)


def plot_confusion_matrix(
    test_preds_df: pd.DataFrame,
    pred_col: str = "Baseline Prediction",
    title: str = "Held-Out Test Confusion Matrix (n = 885)",
) -> go.Figure:
    cm = confusion_matrix(
        test_preds_df["Actual"],
        test_preds_df[pred_col],
        labels=CLASS_ORDER,
    )
    fig = px.imshow(
        cm,
        x=CLASS_ORDER,
        y=CLASS_ORDER,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Outcome", y="Actual Outcome", color="Students"),
        title=title,
    )
    fig.update_layout(coloraxis_showscale=False)
    return _apply_clean_layout(fig, height=380)
