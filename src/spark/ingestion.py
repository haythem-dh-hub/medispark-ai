"""File ingestion utilities for Spark DataFrames."""

import json
from pathlib import Path
import shutil
from typing import BinaryIO

import pandas as pd
import pyarrow.parquet as pq
from pyspark import StorageLevel
from pyspark.sql import DataFrame

from src.config.settings import settings
from src.spark.spark_session import get_spark


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".parquet"}


def save_uploaded_file(file_obj: BinaryIO, filename: str) -> Path:
    """Persist an uploaded file to the raw data directory."""

    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    destination = settings.raw_data_dir / Path(filename).name
    file_obj.seek(0)
    with destination.open("wb") as handle:
        shutil.copyfileobj(file_obj, handle)
    return destination


def load_dataframe(path: str | Path) -> DataFrame:
    """Load CSV, Excel, JSON, or Parquet data into a Spark DataFrame."""

    spark = get_spark()
    file_path = Path(path)
    extension = file_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension}")

    if extension == ".csv":
        df = spark.read.option("header", "true").option("inferSchema", "true").csv(str(file_path))
    elif extension == ".json":
        df = spark.read.option("inferSchema", "true").json(str(file_path))
    elif extension == ".parquet":
        df = spark.read.parquet(str(file_path))
    else:
        # Excel is not a native Spark source without an external connector.
        # This path is intended for smaller clinical extracts and metadata files.
        pandas_df = pd.read_excel(file_path, engine="openpyxl")
        df = spark.createDataFrame(pandas_df)

    return register_records_view(df)


def register_records_view(df: DataFrame, persist: bool | None = None) -> DataFrame:
    """Cache a DataFrame and register it as the records Spark SQL temp view."""

    should_persist = settings.cache_dataframes if persist is None else persist
    registered = df.persist(StorageLevel.MEMORY_AND_DISK) if should_persist else df
    registered.createOrReplaceTempView("records")
    return registered


def save_processed_parquet(df: DataFrame, output_path: str | Path | None = None) -> Path:
    """Write processed data to Parquet with overwrite mode."""

    target = Path(output_path or settings.processed_dataset_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.write.mode("overwrite").parquet(str(target))
    save_active_dataset_path(target)
    return target


def save_active_dataset_path(path: str | Path) -> None:
    """Persist the path used by the API as the active Spark dataset."""

    settings.active_dataset_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"path": str(Path(path).resolve())}
    settings.active_dataset_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def get_active_dataset_path() -> Path:
    """Return the active dataset path, falling back to the processed default."""

    if settings.active_dataset_path.exists():
        payload = json.loads(settings.active_dataset_path.read_text(encoding="utf-8"))
        return Path(payload["path"])
    return settings.processed_dataset_path


def row_count_for_path(path: str | Path, df: DataFrame) -> int:
    """Return row count, using Parquet metadata when available."""

    file_path = Path(path)
    if file_path.suffix.lower() == ".parquet" and file_path.is_file():
        parquet_file = pq.ParquetFile(file_path)
        return parquet_file.metadata.num_rows
    return df.count()


def load_processed_dataset() -> DataFrame:
    """Load the latest processed Parquet dataset and register the records view."""

    dataset_path = get_active_dataset_path()
    if not dataset_path.exists():
        raise FileNotFoundError("Processed dataset not found. Upload data first.")
    return load_dataframe(dataset_path)
