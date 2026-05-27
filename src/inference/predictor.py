"""Prediction service for registered models."""

from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.ml.model_registry import load_registry, load_sklearn_model


class CardiovascularPredictor:
    """Load the best registered model and score patient records."""

    def __init__(self, model_name: str | None = None):
        registry = load_registry()
        self.model_name = model_name or registry.get("best_model")
        if not self.model_name:
            raise FileNotFoundError("No best model registered. Train a model first.")
        self.entry = registry[self.model_name]

    def predict(self, patient_data: dict[str, Any]) -> dict[str, Any]:
        """Return risk score, class label, confidence, and model name."""

        features = self.entry["metadata"].get("features", [])
        frame = pd.DataFrame([{feature: patient_data.get(feature) for feature in features}])
        if self.entry["type"] == "sklearn":
            model = load_sklearn_model(self.model_name)
            probability = float(model.predict_proba(frame)[:, 1][0])
        elif self.entry["type"] == "keras":
            from tensorflow import keras

            preprocessor = joblib.load(self.entry["metadata"]["preprocessor_path"])
            model = keras.models.load_model(self.entry["path"])
            transformed = np.asarray(preprocessor.transform(frame)).astype("float32")
            probability = float(model.predict(transformed, verbose=0).reshape(-1)[0])
        else:
            raise ValueError(f"Unsupported model type: {self.entry['type']}")

        return {
            "risk_score": probability,
            "prediction": int(probability >= 0.5),
            "confidence": probability if probability >= 0.5 else 1 - probability,
            "model_used": self.model_name,
        }

