"""PostgreSQL connection utilities."""

from contextlib import contextmanager
import logging
from typing import Iterator

import psycopg2
from psycopg2.extensions import connection

from src.config.settings import settings

logger = logging.getLogger(__name__)


@contextmanager
def get_connection() -> Iterator[connection]:
    """Yield a PostgreSQL connection using DATABASE_URL."""

    conn = psycopg2.connect(settings.database_url)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_database() -> None:
    """Create core tables if they do not already exist."""

    statements = [
        """
        CREATE TABLE IF NOT EXISTS datasets (
            id SERIAL PRIMARY KEY,
            name TEXT NOT NULL,
            source TEXT NOT NULL,
            row_count BIGINT NOT NULL,
            upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS model_runs (
            id SERIAL PRIMARY KEY,
            model_name TEXT NOT NULL,
            accuracy DOUBLE PRECISION,
            auc DOUBLE PRECISION,
            f1 DOUBLE PRECISION,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id SERIAL PRIMARY KEY,
            patient_data JSONB NOT NULL,
            risk_score DOUBLE PRECISION NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """,
    ]
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                for statement in statements:
                    cur.execute(statement)
    except Exception as exc:
        logger.warning("Database initialization skipped: %s", exc)

