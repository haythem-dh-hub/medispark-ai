"""Model training and metric orchestration service."""

import logging
from typing import Any

from src.api.middleware.errors import ApiError
from src.database.repositories.model_run_repository import ModelRunRepository
from src.ml.evaluation import (
    best_model_name,
    load_metrics,
    model_comparison,
    save_confusion_matrix_plot,
    save_metrics,
    save_roc_plot,
)
from src.ml.model_registry import mark_best_model
from src.ml.preprocessing import label_suggestions, prepare_training_data
from src.ml.train_tensorflow import train_tensorflow
from src.ml.train_xgboost import train_xgboost
from src.spark.ingestion import load_processed_dataset

logger = logging.getLogger(__name__)


class ModelService:
    """Train, compare, and expose model evaluation artifacts."""

    def __init__(self) -> None:
        self.runs = ModelRunRepository()

    def train(
        self,
        models: list[str] | None = None,
        label_column: str | None = None,
        max_rows: int | None = None,
    ) -> dict[str, Any]:
        """Train selected models and persist metrics."""

        requested = models or ["xgboost", "tensorflow"]
        try:
            df = load_processed_dataset().drop("features", "raw_features")
        except FileNotFoundError as exc:
            raise ApiError("Upload and preprocess a dataset before training", 404) from exc

        try:
            data = prepare_training_data(df, label_column=label_column, max_rows=max_rows)
        except ValueError as exc:
            suggestions = label_suggestions(df.columns)
            message = str(exc)
            if suggestions:
                message = f"{message}. Suggested label columns: {', '.join(suggestions[:8])}"
            raise ApiError(message, 400) from exc
        results: dict[str, Any] = {}
        errors: dict[str, str] = {}

        trainers = {"xgboost": train_xgboost, "tensorflow": train_tensorflow}
        for name in requested:
            if name not in trainers:
                errors[name] = "Unsupported model"
                continue
            try:
                results[name] = trainers[name](data)
                metrics = results[name]["metrics"]
                self.runs.create(name, metrics["accuracy"], metrics["roc_auc"], metrics["f1"])
            except Exception as exc:
                logger.exception("Training failed for %s", name)
                errors[name] = str(exc)

        if not results:
            raise ApiError("No models trained successfully", 500)

        metrics_by_model = {name: result["metrics"] for name, result in results.items()}
        best = best_model_name(metrics_by_model)
        mark_best_model(best)
        curves = {name: result["roc_curve"] for name, result in results.items()}
        save_roc_plot(curves)
        save_confusion_matrix_plot(metrics_by_model[best]["confusion_matrix"], best)
        payload = {
            "best_model": best,
            "training_rows": len(data.y_train) + len(data.y_test),
            "metrics": metrics_by_model,
            "curves": curves,
            "comparison": model_comparison(metrics_by_model),
            "errors": errors,
        }
        save_metrics(payload)
        return payload

    def metrics(self) -> dict[str, Any]:
        """Return latest persisted metrics."""

        return load_metrics()

    def compare(self) -> list[dict[str, Any]]:
        """Return model comparison from latest metrics."""

        metrics = load_metrics().get("metrics", {})
        return model_comparison(metrics) if metrics else []
