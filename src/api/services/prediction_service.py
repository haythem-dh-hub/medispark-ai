"""Prediction orchestration service."""

from typing import Any

from src.database.repositories.prediction_repository import PredictionRepository
from src.inference.predictor import CardiovascularPredictor


class PredictionService:
    """Score patient payloads and persist prediction metadata."""

    def __init__(self) -> None:
        self.repository = PredictionRepository()

    def predict(self, patient_data: dict[str, Any], model_name: str | None = None) -> dict[str, Any]:
        """Run model inference for one patient payload."""

        predictor = CardiovascularPredictor(model_name=model_name)
        result = predictor.predict(patient_data)
        self.repository.create(patient_data, result["risk_score"])
        return result

