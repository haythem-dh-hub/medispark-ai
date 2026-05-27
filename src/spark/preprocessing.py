"""Spark ML preprocessing pipeline for cardiovascular records."""

from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame

from src.spark.quality import categorical_columns, numeric_columns
from src.spark.transformations import iqr_filter, optimize_partitions, remove_duplicates


def build_preprocessing_pipeline(df: DataFrame, label_column: str | None = None) -> tuple[Pipeline, str]:
    """Build a reusable Spark ML pipeline for mixed clinical feature columns."""

    numeric = [c for c in numeric_columns(df) if c != label_column]
    categorical = [c for c in categorical_columns(df) if c != label_column]
    stages = []

    imputed_numeric = [f"{column}_imputed" for column in numeric]
    if numeric:
        stages.append(Imputer(inputCols=numeric, outputCols=imputed_numeric).setStrategy("median"))

    encoded_features = []
    for column in categorical:
        indexed = f"{column}_indexed"
        encoded = f"{column}_encoded"
        stages.append(StringIndexer(inputCol=column, outputCol=indexed, handleInvalid="keep"))
        stages.append(OneHotEncoder(inputCols=[indexed], outputCols=[encoded]))
        encoded_features.append(encoded)

    feature_inputs = imputed_numeric + encoded_features
    raw_features = "raw_features"
    features = "features"
    stages.append(VectorAssembler(inputCols=feature_inputs, outputCol=raw_features, handleInvalid="keep"))
    stages.append(StandardScaler(inputCol=raw_features, outputCol=features, withMean=False, withStd=True))
    return Pipeline(stages=stages), features


def preprocess_records(df: DataFrame, label_column: str | None = None) -> DataFrame:
    """Clean records, filter numeric outliers, and add a scaled features vector."""

    deduped = remove_duplicates(df)
    numeric = [c for c in numeric_columns(deduped) if c != label_column]
    filtered = iqr_filter(deduped, numeric[:10]) if numeric else deduped
    optimized = optimize_partitions(filtered).cache()
    pipeline, _ = build_preprocessing_pipeline(optimized, label_column)
    model = pipeline.fit(optimized)
    return model.transform(optimized)
