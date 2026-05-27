"""Memory-aware training dataset preparation."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config.settings import settings


DEFAULT_LABEL_CANDIDATES = [
    "target",
    "label",
    "cardio",
    "cardiovascular_disease",
    "heart_disease",
    "disease",
    "risk",
    "_michd",
    "michd",
    "cvd",
    "stroke",
    "hadheartattack",
    "hadangina",
]


def label_suggestions(columns: list[str]) -> list[str]:
    """Rank likely label columns from a dataset schema."""

    lower_candidates = set(DEFAULT_LABEL_CANDIDATES)
    suggestions = []
    for column in columns:
        lowered = column.lower()
        if lowered in lower_candidates or any(token in lowered for token in ["target", "label", "heart", "cardio"]):
            suggestions.append(column)
    return suggestions


@dataclass(frozen=True)
class TrainingData:
    """Prepared train/test arrays and metadata."""

    x_train: Any
    x_test: Any
    y_train: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    feature_columns: list[str]
    label_column: str
    class_weight: dict[int, float]


def infer_label_column(columns: list[str], requested: str | None = None) -> str:
    """Find the target label column from a request or common medical names."""

    if requested:
        if requested not in columns:
            raise ValueError(f"Label column '{requested}' not found")
        return requested
    lower_map = {column.lower(): column for column in columns}
    for candidate in DEFAULT_LABEL_CANDIDATES:
        if candidate in lower_map:
            return lower_map[candidate]
    suggestions = label_suggestions(columns)
    if suggestions:
        joined = ", ".join(suggestions[:8])
        raise ValueError(f"Label column is required. Possible labels: {joined}")
    raise ValueError("Label column is required when no common label name exists")


def scalar_columns(df: DataFrame) -> list[str]:
    """Return columns that can safely convert to pandas tabular data."""

    blocked_prefixes = ("array", "map", "struct", "vector")
    return [
        field.name
        for field in df.schema.fields
        if not field.dataType.simpleString().startswith(blocked_prefixes)
    ]


def spark_to_pandas_sample(
    df: DataFrame,
    label_column: str | None = None,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Convert a bounded stratified Spark sample to pandas."""

    limit = max_rows or settings.max_training_rows
    label = infer_label_column(df.columns, label_column)
    columns = [column for column in scalar_columns(df) if column not in {"features", "raw_features"}]
    if label not in columns:
        raise ValueError(f"Label column '{label}' is not a scalar training column")

    selected = df.select(*[F.col(column) for column in columns]).dropna(subset=[label])
    counts = {row[label]: row["count"] for row in selected.groupBy(label).count().collect()}
    total = sum(counts.values())
    if total == 0:
        raise ValueError("No training rows remain after dropping null labels")

    if total > limit:
        fraction = min(limit / total, 1.0)
        sampled = selected.sampleBy(label, fractions={key: fraction for key in counts}, seed=42).limit(limit)
    else:
        sampled = selected

    return sampled.coalesce(min(sampled.rdd.getNumPartitions(), 8)).toPandas()


def build_preprocessor(frame: pd.DataFrame, label_column: str) -> ColumnTransformer:
    """Create a mixed-type sklearn preprocessing transformer."""

    features = frame.drop(columns=[label_column])
    numeric_features = features.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [col for col in features.columns if col not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def compute_class_weight(y: np.ndarray) -> dict[int, float]:
    """Compute simple inverse-frequency class weights for binary labels."""

    classes, counts = np.unique(y, return_counts=True)
    total = len(y)
    return {int(cls): float(total / (len(classes) * count)) for cls, count in zip(classes, counts)}


def prepare_training_data(
    df: DataFrame,
    label_column: str | None = None,
    max_rows: int | None = None,
    test_size: float = 0.2,
) -> TrainingData:
    """Prepare stratified train/test splits from a Spark DataFrame."""

    frame = spark_to_pandas_sample(df, label_column=label_column, max_rows=max_rows)
    label = infer_label_column(frame.columns.tolist(), label_column)
    frame = frame.dropna(subset=[label]).copy()
    y = frame[label].astype(int).to_numpy()
    x = frame.drop(columns=[label])

    x_train_df, x_test_df, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y,
    )
    train_frame = x_train_df.copy()
    train_frame[label] = y_train
    preprocessor = build_preprocessor(train_frame, label)
    x_train = preprocessor.fit_transform(x_train_df)
    x_test = preprocessor.transform(x_test_df)
    return TrainingData(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        feature_columns=x.columns.tolist(),
        label_column=label,
        class_weight=compute_class_weight(y_train),
    )
