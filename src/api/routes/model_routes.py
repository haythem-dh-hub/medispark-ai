"""Model training, metrics, and prediction routes."""

from flask import Blueprint, request

from src.api.middleware.errors import ApiError
from src.api.services.model_service import ModelService
from src.api.services.prediction_service import PredictionService
from src.api.utils.responses import success_response

model_bp = Blueprint("model", __name__, url_prefix="/api/model")
model_service = ModelService()
prediction_service = PredictionService()


@model_bp.post("/train")
def train_models():
    """Train XGBoost and/or TensorFlow models."""

    payload = request.get_json(silent=True) or {}
    models = payload.get("models")
    label_column = payload.get("label_column")
    max_rows = int(payload["max_rows"]) if payload.get("max_rows") else None
    if max_rows is not None:
        max_rows = max(1000, min(max_rows, 200000))
    return success_response(
        model_service.train(models=models, label_column=label_column, max_rows=max_rows),
        "training complete",
    )


@model_bp.get("/metrics")
def get_metrics():
    """Return latest model metrics."""

    return success_response(model_service.metrics())


@model_bp.post("/predict")
def predict():
    """Predict cardiovascular disease risk for one patient."""

    payload = request.get_json(silent=True) or {}
    patient_data = payload.get("patient_data")
    if not isinstance(patient_data, dict):
        raise ApiError("patient_data must be an object", 400)
    result = prediction_service.predict(patient_data, model_name=payload.get("model_name"))
    return success_response(result, "prediction complete")


@model_bp.get("/compare")
def compare_models():
    """Return model comparison table."""

    return success_response(model_service.compare())
