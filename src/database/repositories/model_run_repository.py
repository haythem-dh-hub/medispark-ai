"""Repository for model training runs."""

import logging
from typing import Any

from src.database.connection import get_connection

logger = logging.getLogger(__name__)


class ModelRunRepository:
    """Read and write model metric rows."""

    def create(self, model_name: str, accuracy: float, auc: float, f1: float) -> None:
        """Insert a completed model training run."""

        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO model_runs (model_name, accuracy, auc, f1)
                        VALUES (%s, %s, %s, %s)
                        """,
                        (model_name, accuracy, auc, f1),
                    )
        except Exception as exc:
            logger.warning("Unable to persist model run: %s", exc)

    def recent(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return recent model runs."""

        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, model_name, accuracy, auc, f1, timestamp
                        FROM model_runs
                        ORDER BY timestamp DESC
                        LIMIT %s
                        """,
                        (limit,),
                    )
                    rows = cur.fetchall()
        except Exception as exc:
            logger.warning("Unable to read model runs: %s", exc)
            return []
        return [
            {
                "id": row[0],
                "model_name": row[1],
                "accuracy": row[2],
                "auc": row[3],
                "f1": row[4],
                "timestamp": row[5].isoformat() if row[5] else None,
            }
            for row in rows
        ]

