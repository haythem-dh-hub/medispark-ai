"""Model evaluation and comparison helpers."""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config.settings import settings


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    """Calculate binary classification metrics."""

    predictions = (probabilities >= 0.5).astype(int)
    auc = roc_auc_score(y_true, probabilities) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(auc),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
    }


def roc_curve_points(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, list[float]]:
    """Return false-positive and true-positive ROC curve points."""

    fpr, tpr, _ = roc_curve(y_true, probabilities)
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist()}


def model_comparison(metrics: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Create a sorted model comparison table using ROC-AUC."""

    rows = [
        {
            "model_name": name,
            "accuracy": values.get("accuracy", 0),
            "precision": values.get("precision", 0),
            "recall": values.get("recall", 0),
            "f1": values.get("f1", 0),
            "roc_auc": values.get("roc_auc", 0),
        }
        for name, values in metrics.items()
    ]
    return sorted(rows, key=lambda row: row["roc_auc"], reverse=True)


def best_model_name(metrics: dict[str, dict[str, Any]]) -> str:
    """Select the best model by ROC-AUC."""

    return model_comparison(metrics)[0]["model_name"]


def save_metrics(metrics: dict[str, Any], path: str | Path | None = None) -> Path:
    """Persist metrics as JSON."""

    target = Path(path or settings.metrics_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    return target


def load_metrics() -> dict[str, Any]:
    """Load the latest metrics JSON."""

    if not settings.metrics_path.exists():
        return {}
    return json.loads(settings.metrics_path.read_text(encoding="utf-8"))


def save_roc_plot(curves: dict[str, dict[str, list[float]]]) -> Path:
    """Save an interactive ROC comparison plot as HTML."""

    fig = go.Figure()
    for name, points in curves.items():
        fig.add_trace(go.Scatter(x=points["fpr"], y=points["tpr"], mode="lines", name=name))
    fig.update_layout(title="ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    path = settings.reports_dir / "roc_curves.html"
    fig.write_html(path)
    return path


def save_confusion_matrix_plot(matrix: list[list[int]], model_name: str) -> Path:
    """Save a confusion matrix image for reports."""

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set_title(f"{model_name} Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center")
    path = settings.reports_dir / f"{model_name}_confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def save_feature_importance_chart(importances: list[float], model_name: str, top_n: int = 25) -> Path:
    """Save a feature importance bar chart as HTML."""

    indexed = sorted(enumerate(importances), key=lambda item: item[1], reverse=True)[:top_n]
    labels = [f"feature_{idx}" for idx, _ in indexed]
    values = [float(value) for _, value in indexed]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h"))
    fig.update_layout(title=f"{model_name} Feature Importance", xaxis_title="Importance")
    path = settings.reports_dir / f"{model_name}_feature_importance.html"
    fig.write_html(path)
    return path
