"""Data orchestration service for uploads, records, and quality."""

from pathlib import Path
from typing import Any, BinaryIO

from pyspark.sql import DataFrame

from src.api.middleware.errors import ApiError
from src.config.settings import settings
from src.database.repositories.dataset_repository import DatasetRepository
from src.spark.ingestion import (
    get_active_dataset_path,
    load_dataframe,
    load_processed_dataset,
    row_count_for_path,
    save_active_dataset_path,
    save_processed_parquet,
    save_uploaded_file,
)
from src.spark.preprocessing import preprocess_records
from src.spark.quality import (
    generate_quality_report,
    load_quality_report,
    numeric_columns,
    save_quality_report,
    schema_report,
)
from src.spark.transformations import basic_statistics, optimize_partitions, paginated_records


class DataService:
    """Coordinate Spark-backed dataset operations."""

    def __init__(self) -> None:
        self.datasets = DatasetRepository()

    def upload_dataset(self, file_obj: BinaryIO, filename: str, label_column: str | None = None) -> dict[str, Any]:
        """Save, load, profile, and persist uploaded data."""

        raw_path = save_uploaded_file(file_obj, filename)
        raw_df = load_dataframe(raw_path)
        row_count = row_count_for_path(raw_path, raw_df)
        if settings.run_full_preprocessing_on_upload:
            processed_df = preprocess_records(raw_df, label_column=label_column)
            processing_mode = "full_preprocessing"
            active_path = save_processed_parquet(processed_df)
        elif raw_path.suffix.lower() == ".parquet":
            save_active_dataset_path(raw_path)
            processing_mode = "fast_ingest_parquet"
            active_path = raw_path
        else:
            processed_df = optimize_partitions(raw_df)
            processing_mode = "fast_ingest"
            active_path = save_processed_parquet(processed_df)

        if settings.upload_quality_mode == "full":
            report = generate_quality_report(raw_df, row_count=row_count)
        else:
            report = schema_report(raw_df, row_count)
            save_quality_report(report)
        self.datasets.create(Path(filename).name, str(raw_path), row_count)
        return {
            "filename": Path(filename).name,
            "row_count": row_count,
            "processing_mode": processing_mode,
            "schema": report["schema"],
            "processed_path": str(active_path),
        }

    def active_dataframe(self) -> DataFrame:
        """Load the active processed dataset."""

        try:
            return load_processed_dataset()
        except FileNotFoundError as exc:
            raise ApiError(str(exc), 404) from exc

    def records(
        self,
        columns: list[str] | None = None,
        where_sql: str | None = None,
        page: int = 1,
        page_size: int = 100,
    ) -> dict[str, Any]:
        """Return paginated record rows using Spark SQL."""

        self.active_dataframe()
        df = paginated_records(columns=columns, where_sql=where_sql, page=page, page_size=page_size)
        pdf = df.limit(settings.preview_limit).toPandas()
        return {
            "page": page,
            "page_size": page_size,
            "columns": pdf.columns.tolist(),
            "records": pdf.astype(object).where(pdf.notna(), None).to_dict(orient="records"),
        }

    def quality(self) -> dict[str, Any]:
        """Return cached data quality report, regenerating if needed."""

        report = load_quality_report()
        if report:
            return report
        df = self.active_dataframe()
        return generate_quality_report(df)

    def columns(self) -> dict[str, Any]:
        """Return active dataset columns for frontend selectors."""

        df = self.active_dataframe()
        return {
            "columns": df.columns,
            "schema": [{"name": f.name, "type": f.dataType.simpleString()} for f in df.schema.fields],
        }

    def overview(self) -> dict[str, Any]:
        """Return high-level dataset information for dashboards."""

        df = self.active_dataframe()
        dataset = self.datasets.latest()
        quality = load_quality_report()
        active_path = get_active_dataset_path()
        numeric = numeric_columns(df)
        statistics = basic_statistics(df, numeric[:8]) if settings.compute_dashboard_statistics else {}
        preprocessing_percent = 0
        if dataset:
            preprocessing_percent += 35
        if active_path.exists():
            preprocessing_percent += 45
        if quality:
            preprocessing_percent += 20
        return {
            "dataset": dataset,
            "row_count": dataset["row_count"] if dataset else None,
            "column_count": len(df.columns),
            "active_path": str(active_path),
            "preprocessing": {
                "percent": preprocessing_percent,
                "profile_mode": quality.get("profile_mode", "pending"),
                "is_ready": preprocessing_percent == 100,
            },
            "schema": [{"name": f.name, "type": f.dataType.simpleString()} for f in df.schema.fields],
            "statistics": statistics,
        }
