"""Repository for dataset metadata."""

import logging
from typing import Any

from src.database.connection import get_connection

logger = logging.getLogger(__name__)


class DatasetRepository:
    """Read and write uploaded dataset metadata."""

    def create(self, name: str, source: str, row_count: int) -> None:
        """Insert one dataset metadata row."""

        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO datasets (name, source, row_count)
                        VALUES (%s, %s, %s)
                        """,
                        (name, source, row_count),
                    )
        except Exception as exc:
            logger.warning("Unable to persist dataset metadata: %s", exc)

    def latest(self) -> dict[str, Any] | None:
        """Return the latest dataset metadata row."""

        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, name, source, row_count, upload_date
                        FROM datasets
                        ORDER BY upload_date DESC
                        LIMIT 1
                        """
                    )
                    row = cur.fetchone()
        except Exception as exc:
            logger.warning("Unable to read dataset metadata: %s", exc)
            return None
        if not row:
            return None
        return {
            "id": row[0],
            "name": row[1],
            "source": row[2],
            "row_count": row[3],
            "upload_date": row[4].isoformat() if row[4] else None,
        }

