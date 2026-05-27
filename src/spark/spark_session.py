"""Singleton Spark session management."""

import logging
from threading import Lock

from pyspark.sql import SparkSession

from src.config.settings import settings

logger = logging.getLogger(__name__)


class SparkSessionManager:
    """Create and reuse one configured SparkSession per process."""

    _instance: SparkSession | None = None
    _lock = Lock()

    @classmethod
    def get_session(cls) -> SparkSession:
        """Return a configured SparkSession singleton."""

        with cls._lock:
            if cls._instance is None:
                logger.info("Starting Spark session")
                cls._instance = (
                    SparkSession.builder.appName(settings.app_name)
                    .master(settings.spark_master)
                    .config("spark.driver.memory", settings.spark_driver_memory)
                    .config("spark.executor.memory", settings.spark_executor_memory)
                    .config("spark.sql.shuffle.partitions", settings.spark_shuffle_partitions)
                    .config("spark.sql.execution.arrow.pyspark.enabled", "true")
                    .config("spark.sql.execution.arrow.maxRecordsPerBatch", "5000")
                    .config("spark.network.timeout", "600s")
                    .config("spark.executor.heartbeatInterval", "60s")
                    .config("spark.shuffle.io.connectionTimeout", "600s")
                    .getOrCreate()
                )
                cls._instance.sparkContext.setLogLevel("WARN")
        return cls._instance

    @classmethod
    def stop_session(cls) -> None:
        """Stop the active SparkSession, if present."""

        with cls._lock:
            if cls._instance is not None:
                cls._instance.stop()
                cls._instance = None


def get_spark() -> SparkSession:
    """Convenience wrapper for SparkSessionManager.get_session."""

    return SparkSessionManager.get_session()
