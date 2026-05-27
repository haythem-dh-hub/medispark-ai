"""Filesystem model registry for trained artifacts."""

import json
from pathlib import Path
from typing import Any

import joblib

from src.config.settings import settings


REGISTRY_PATH = settings.models_dir / "registry.json"


def save_sklearn_artifact(model: Any, name: str, metadata: dict[str, Any]) -> Path:
    """Save a sklearn-compatible model and update registry metadata."""

    settings.models_dir.mkdir(parents=True, exist_ok=True)
    path = settings.models_dir / f"{name}.joblib"
    joblib.dump(model, path)
    register_model(name, "sklearn", path, metadata)
    return path


def save_preprocessor(preprocessor: Any, name: str) -> Path:
    """Save a fitted preprocessing transformer."""

    path = settings.models_dir / f"{name}_preprocessor.joblib"
    joblib.dump(preprocessor, path)
    return path


def register_model(name: str, model_type: str, path: Path, metadata: dict[str, Any]) -> None:
    """Add or replace one model entry in the JSON registry."""

    registry = load_registry()
    registry[name] = {
        "name": name,
        "type": model_type,
        "path": str(path),
        "metadata": metadata,
    }
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2, default=str), encoding="utf-8")


def mark_best_model(name: str) -> None:
    """Record the best model name in the registry."""

    registry = load_registry()
    registry["best_model"] = name
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2, default=str), encoding="utf-8")


def load_registry() -> dict[str, Any]:
    """Load registry metadata from disk."""

    if not REGISTRY_PATH.exists():
        return {}
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def load_sklearn_model(name: str) -> Any:
    """Load a sklearn-compatible model artifact by registry name."""

    entry = load_registry().get(name)
    if not entry:
        raise FileNotFoundError(f"Model '{name}' is not registered")
    return joblib.load(entry["path"])

