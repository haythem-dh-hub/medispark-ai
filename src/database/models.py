"""Lightweight data transfer models for database records."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class DatasetRecord:
    """Metadata for an uploaded dataset."""

    name: str
    source: str
    row_count: int
    upload_date: datetime | None = None


@dataclass(frozen=True)
class ModelRun:
    """Persisted training run metrics."""

    model_name: str
    accuracy: float
    auc: float
    f1: float
    timestamp: datetime | None = None


@dataclass(frozen=True)
class PredictionRecord:
    """Persisted prediction result."""

    patient_data: dict[str, Any]
    risk_score: float
    timestamp: datetime | None = None

