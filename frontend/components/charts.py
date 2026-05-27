"""Plotly chart helpers for Streamlit pages."""

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go


def metric_bar(comparison: list[dict[str, Any]]) -> go.Figure:
    """Render model ROC-AUC comparison bars."""

    frame = pd.DataFrame(comparison)
    if frame.empty:
        return go.Figure()
    return px.bar(frame, x="model_name", y="roc_auc", color="model_name", title="Model ROC-AUC")


def roc_curve_chart(metrics: dict[str, Any]) -> go.Figure:
    """Render ROC curves when curve points are available."""

    fig = go.Figure()
    for name, values in metrics.get("curves", {}).items():
        fig.add_trace(go.Scatter(x=values["fpr"], y=values["tpr"], mode="lines", name=name))
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return fig


def confusion_matrix_chart(matrix: list[list[int]], title: str) -> go.Figure:
    """Render a confusion matrix heatmap."""

    return px.imshow(matrix, text_auto=True, color_continuous_scale="Blues", title=title)


def histogram(frame: pd.DataFrame, column: str, title: str) -> go.Figure:
    """Render a histogram for a selected column."""

    return px.histogram(frame, x=column, nbins=40, title=title)


def correlation_heatmap(frame: pd.DataFrame) -> go.Figure:
    """Render a numeric correlation heatmap."""

    numeric = frame.select_dtypes(include="number")
    if numeric.empty:
        return go.Figure()
    corr = numeric.corr().round(3)
    return ff.create_annotated_heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="RdBu",
        showscale=True,
    )

