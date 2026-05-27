"""Application settings loaded from environment variables."""

from dataclasses import dataclass
from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Central configuration for API, Spark, data, models, and database."""

    app_name: str = os.getenv("APP_NAME", "MediSpark AI")
    flask_env: str = os.getenv("FLASK_ENV", "production")
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "5000"))
    cors_origins: str = os.getenv("CORS_ORIGINS", "*")

    spark_master: str = os.getenv("SPARK_MASTER", "local[*]")
    spark_driver_memory: str = os.getenv("SPARK_DRIVER_MEMORY", "4g")
    spark_executor_memory: str = os.getenv("SPARK_EXECUTOR_MEMORY", "4g")
    spark_shuffle_partitions: int = int(os.getenv("SPARK_SHUFFLE_PARTITIONS", "64"))
    cache_dataframes: bool = os.getenv("CACHE_DATAFRAMES", "false").lower() == "true"

    raw_data_dir: Path = BASE_DIR / "data" / "raw"
    processed_data_dir: Path = BASE_DIR / "data" / "processed"
    reports_dir: Path = BASE_DIR / "reports"
    models_dir: Path = BASE_DIR / "models"

    processed_dataset_path: Path = processed_data_dir / "cardio_records.parquet"
    quality_report_path: Path = reports_dir / "data_quality.json"
    active_dataset_path: Path = reports_dir / "active_dataset.json"
    metrics_path: Path = reports_dir / "model_metrics.json"

    max_training_rows: int = int(os.getenv("MAX_TRAINING_ROWS", "50000"))
    preview_limit: int = int(os.getenv("PREVIEW_LIMIT", "1000"))
    quality_distribution_columns: int = int(os.getenv("QUALITY_DISTRIBUTION_COLUMNS", "6"))
    upload_quality_mode: str = os.getenv("UPLOAD_QUALITY_MODE", "quick")
    compute_dashboard_statistics: bool = os.getenv("COMPUTE_DASHBOARD_STATISTICS", "false").lower() == "true"
    run_full_preprocessing_on_upload: bool = (
        os.getenv("RUN_FULL_PREPROCESSING_ON_UPLOAD", "false").lower() == "true"
    )

    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://medispark:medispark@localhost:5432/medispark",
    )


settings = Settings()


def ensure_directories() -> None:
    """Create runtime directories if they do not exist."""

    for path in (
        settings.raw_data_dir,
        settings.processed_data_dir,
        settings.reports_dir,
        settings.models_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
